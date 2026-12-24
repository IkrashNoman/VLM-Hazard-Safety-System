"""
web/server.py
-------------
Lightweight Python backend (stdlib http.server — zero extra dependencies!)
that serves the Responsible VLM Public Safety dashboard AND exposes real-time
GPU inference endpoints for the Live Decision Simulator:

  - GET  /                   -> redirects to /web/index.html
  - GET  /api/status         -> hardware, model readiness, GA parameters
  - GET  /api/demo-images    -> returns 8 curated images from valid + test splits
  - POST /api/analyze        -> runs YOLOv8s + BLIP (optional fast skip_vlm mode)
                                + Symbolic Rules + GA Ensemble + Ethical Safeguards
                                on a demo image, uploaded image, or live camera frame.

Run from the project root:
  .\\venv\\Scripts\\python.exe web\\server.py
Then open:
  http://localhost:8000/web/index.html
"""

import base64
import csv
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time

from PIL import Image, ImageFilter, ImageStat
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
PORT = 8000

HIGH_RISK_OBSTACLES = {
    "Manhole",
    "Stairs",
    "Traffic Cone",
    "Traffic Barrel",
    "Electrical Box",
    "Electrical Pole",
    "Fire hydrant",
    "Dustbin",
    "Bicycle Rack",
}
MEDIUM_RISK_OBJECTS = {
    "Chair",
    "Plant Pot",
    "Bench",
    "Guard rail",
    "Car",
    "Truck",
    "Bus",
    "Motorcycle",
    "Bike",
}
HIGH_RISK_WORDS = [
    "cone", "barrel", "manhole", "drain", "stair", "steps", "hydrant",
    "trash", "garbage", "dumpster", "dustbin", "obstacle", "blocked",
    "spill", "hole", "broken", "debris", "pole", "electrical box",
]
MED_RISK_WORDS = [
    "car", "truck", "bus", "motorcycle", "motorbike", "scooter",
    "bike", "bicycle", "chair", "bench", "barrier", "fence", "railing", "pot",
]


def score_caption(caption: str) -> tuple[float, list[str]]:
    low = caption.lower()
    high_hits = [w for w in HIGH_RISK_WORDS if w in low]
    med_hits = [w for w in MED_RISK_WORDS if w in low]
    score = 0.0
    if high_hits:
        score = min(1.0, 0.72 + 0.08 * len(high_hits))
    elif med_hits:
        score = min(0.68, 0.35 + 0.10 * len(med_hits))
    return round(score, 4), sorted(set(high_hits + med_hits))


def evaluate_symbolic_rules(
    high_conf: float, med_prom_conf: float, max_area: float, num_det: int, brightness: float
) -> tuple[float, list[str]]:
    score = 0.0
    triggered = []
    if high_conf >= 0.35:
        score += 0.70
        triggered.append("R1_high_risk_obstacle")
    if med_prom_conf >= 0.35 and max_area >= 0.08:
        score += 0.55
        triggered.append("R2_prominent_medium_object")
    if num_det >= 4:
        score += 0.20
        triggered.append("R3_cluttered_scene")
    if brightness < 85.0 and (high_conf >= 0.20 or med_prom_conf >= 0.20):
        score += 0.15
        triggered.append("R4_low_light_caution")
    if not triggered:
        triggered.append("R5_no_hazard_rule_fired")
    return round(min(1.0, score), 4), triggered


def build_recommendation(decision: str, det_summary: list[str], brightness: float) -> str:
    if decision == "ABSTAIN_HUMAN_REVIEW":
        if brightness < 85.0:
            return (
                "Insufficient or conflicting evidence in low-light conditions. "
                "Do NOT rely on automation; escalate for manual human inspection."
            )
        return (
            "Borderline confidence near the decision threshold. "
            "Abstaining from automated hazard decision; route to human reviewer."
        )
    if decision == "FLAG_HAZARD_HUMAN_CONFIRM":
        top = ", ".join(det_summary[:3]) if det_summary else "potential obstacle"
        return (
            f"Potential public-safety hazard detected ({top}). "
            "Recommend human verification before any physical intervention or alert."
        )
    return "No prominent safety hazard detected under current evidence. Continue standard monitoring."


class HybridEngine:
    """Thread-safe wrapper loading YOLOv8s + BLIP + GA params once at startup."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.use_cuda = torch.cuda.is_available()
        self.device = "cuda" if self.use_cuda else "cpu"
        self.dtype = torch.float16 if self.use_cuda else torch.float32

        ga = json.loads((OUTPUT_DIR / "07_ga_best_params.json").read_text(encoding="utf-8"))
        self.ga_params = ga["best_params"]
        self.ga_weights = ga["normalized_weights"]

        best_pt = OUTPUT_DIR / "04_best_model" / "best.pt"
        print(f"Loading YOLOv8s from {best_pt} on {self.device}...")
        self.yolo = YOLO(str(best_pt))

        print(f"Loading BLIP captioner on {self.device} ({self.dtype})...")
        self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base", torch_dtype=self.dtype
        ).to(self.device)
        self.blip.eval()
        print("Engine ready!")

    def analyze(self, rgb: Image.Image, skip_vlm: bool = False, blur_persons: bool = True) -> dict:
        with self.lock:
            t0 = time.perf_counter()
            gray = rgb.convert("L").resize((64, 64))
            brightness = round(float(ImageStat.Stat(gray).mean[0]), 2)

            # 1. YOLOv8s inference
            res = self.yolo.predict(
                source=rgb, imgsz=416, conf=0.10, device=0 if self.use_cuda else "cpu", verbose=False
            )[0]
            img_h, img_w = res.orig_shape
            high_conf, med_prom_conf, max_area = 0.0, 0.0, 0.0
            det_summary = []
            num_det = 0

            if res.boxes is not None and len(res.boxes) > 0:
                num_det = len(res.boxes)
                for b in res.boxes:
                    cname = self.yolo.names[int(b.cls.item())]
                    conf = float(b.conf.item())
                    xyxy = b.xyxy[0].tolist()
                    area = max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])) / max(img_w * img_h, 1.0)
                    max_area = max(max_area, area)
                    if conf >= 0.25:
                        det_summary.append(f"{cname} ({conf:.2f})")
                    if cname in HIGH_RISK_OBSTACLES:
                        high_conf = max(high_conf, conf)
                    elif cname in MEDIUM_RISK_OBJECTS and area >= 0.08:
                        med_prom_conf = max(med_prom_conf, conf)

            yolo_score = round(max(high_conf, med_prom_conf), 4)

            # 2. BLIP captioning (optional fast mode for live camera polling)
            if skip_vlm:
                caption = "(fast camera mode — BLIP skipped)"
                vlm_score = yolo_score * 0.5
                vlm_keywords = []
            else:
                inputs = self.processor(images=rgb, return_tensors="pt").to(self.device, self.dtype)
                with torch.no_grad():
                    out_ids = self.blip.generate(**inputs, max_new_tokens=30)
                caption = self.processor.decode(out_ids[0], skip_special_tokens=True).strip()
                vlm_score, vlm_keywords = score_caption(caption)

            # 3. Symbolic rules
            sym_score, triggered_rules = evaluate_symbolic_rules(
                high_conf, med_prom_conf, max_area, num_det, brightness
            )

            # 4. GA-weighted hybrid fusion
            gp = self.ga_params
            w_sum = gp["w_yolo"] + gp["w_vlm"] + gp["w_symbolic"]
            raw = (gp["w_yolo"] * yolo_score + gp["w_vlm"] * vlm_score + gp["w_symbolic"] * sym_score) / w_sum
            is_ll = brightness < 85.0
            final_score = round(min(1.0, max(0.0, raw + (gp["low_light_boost"] if (is_ll and raw > 0.15) else 0.0))), 4)

            # 5. Ethical safeguards
            conflict = (not skip_vlm) and (abs(yolo_score - vlm_score) >= 0.55)
            uncertain = abs(final_score - gp["decision_thresh"]) < gp["abstain_margin"]
            if uncertain or (is_ll and conflict):
                decision = "ABSTAIN_HUMAN_REVIEW"
                reason = (
                    f"Borderline score ({final_score:.3f}) within ±{gp['abstain_margin']} of {gp['decision_thresh']:.3f}."
                    if uncertain
                    else f"Low-light ({brightness} < 85) with large YOLO–BLIP conflict (|{yolo_score:.2f} - {vlm_score:.2f}| ≥ 0.55)."
                )
            elif final_score >= gp["decision_thresh"]:
                decision = "FLAG_HAZARD_HUMAN_CONFIRM"
                reason = f"Ensemble score {final_score:.3f} ≥ threshold {gp['decision_thresh']:.3f}."
            else:
                decision = "NO_HAZARD_DETECTED"
                reason = f"Ensemble score {final_score:.3f} < threshold {gp['decision_thresh']:.3f}."

            # Annotated JPEG (BGR -> RGB) with optional privacy blurring of Person boxes
            plotted_bgr = res.plot()
            annotated = Image.fromarray(plotted_bgr[:, :, ::-1])
            blurred_persons = 0
            if blur_persons and res.boxes is not None and len(res.boxes) > 0:
                aw, ah = annotated.size
                for b in res.boxes:
                    if self.yolo.names[int(b.cls.item())] == "Person" and float(b.conf.item()) >= 0.20:
                        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                        px, py = int((x2 - x1) * 0.12), int((y2 - y1) * 0.12)
                        rx1, ry1 = max(0, x1 - px), max(0, y1 - py)
                        rx2, ry2 = min(aw, x2 + px), min(ah, y2 + py)
                        if rx2 > rx1 and ry2 > ry1:
                            crop = annotated.crop((rx1, ry1, rx2, ry2)).filter(ImageFilter.GaussianBlur(radius=24))
                            annotated.paste(crop, (rx1, ry1))
                            blurred_persons += 1
            buf = io.BytesIO()
            annotated.save(buf, format="JPEG", quality=85)
            img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "brightness": brightness,
                "yolo_score": yolo_score,
                "vlm_score": vlm_score,
                "symbolic_score": sym_score,
                "ensemble_score": final_score,
                "decision": decision,
                "reason": reason,
                "recommendation": build_recommendation(decision, det_summary, brightness),
                "vlm_caption": caption,
                "vlm_keywords": vlm_keywords,
                "detections": det_summary,
                "triggered_rules": triggered_rules,
                "latency_ms": total_ms,
                "skip_vlm": skip_vlm,
                "blurred_persons": blurred_persons,
                "annotated_image": img_b64,
            }


def load_curated_demo_images() -> list[dict]:
    """Selects 8 diverse images from both `valid` and `test` splits."""
    manifest_path = OUTPUT_DIR / "02_cep_eval_manifest.csv"
    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_id = {r["image_id"]: r for r in rows}
    picked = []
    used = set()

    # Key test edge cases first (abstain + low-light errors + clear hazard)
    for img_id in ("IMG_19258", "IMG_19229", "IMG_19384", "IMG_20329"):
        if img_id in by_id:
            picked.append(by_id[img_id])
            used.add(img_id)

    # Add 4 diverse images from `valid` (mix of hazard/safe and conditions)
    for target_cond, target_haz in (("clear", "1"), ("clear", "0"), ("cluttered_occluded", "1"), ("low_light", "1")):
        for r in rows:
            if r["split"] == "valid" and r["image_id"] not in used and r["condition"] == target_cond and r["hazard_present"] == target_haz:
                picked.append(r)
                used.add(r["image_id"])
                break

    # Top up to 8 if any condition combo wasn't matched
    for r in rows:
        if len(picked) >= 8:
            break
        if r["image_id"] not in used and r["split"] == "valid":
            picked.append(r)
            used.add(r["image_id"])

    return [
        {
            "image_id": r["image_id"],
            "split": r["split"],
            "condition": r["condition"],
            "hazard_present": int(r["hazard_present"]),
            "primary_hazard_type": r["primary_hazard_type"],
            "brightness": float(r["brightness"]),
            "file_path": r["file_path"],
            "url": "/" + r["file_path"],
        }
        for r in picked
    ]


ENGINE: HybridEngine | None = None
DEMO_IMAGES: list[dict] = []


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        # Keep console clean while still showing API requests
        first = str(args[0]) if args else ""
        if "/api/" in first:
            super().log_message(format, *args)

    def _send_json(self, payload: dict | list, status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        if self.path == "/":
            self.send_response(302)
            self.send_header("Location", "/web/index.html")
            self.end_headers()
            return
        if self.path == "/api/status":
            self._send_json(
                {
                    "ready": ENGINE is not None,
                    "device": ENGINE.device if ENGINE else "unknown",
                    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                    "ga_params": ENGINE.ga_params if ENGINE else {},
                    "ga_weights": ENGINE.ga_weights if ENGINE else {},
                }
            )
            return
        if self.path == "/api/demo-images":
            self._send_json(DEMO_IMAGES)
            return
        super().do_GET()

    def do_POST(self):
        if self.path != "/api/analyze":
            self._send_json({"error": "Not found"}, 404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            skip_vlm = bool(body.get("skip_vlm", False))
            blur_persons = bool(body.get("blur_persons", True))

            if body.get("image_data_url"):
                data_url = body["image_data_url"]
                b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
                raw_bytes = base64.b64decode(b64)
                rgb = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                source_label = body.get("label", "live_camera")
            elif body.get("file_path"):
                target = (ROOT / body["file_path"]).resolve()
                if not str(target).startswith(str(ROOT.resolve())) or not target.exists():
                    self._send_json({"error": "Invalid file path"}, 400)
                    return
                with Image.open(target) as im:
                    rgb = im.convert("RGB")
                source_label = body["file_path"]
            else:
                self._send_json({"error": "Provide image_data_url or file_path"}, 400)
                return

            result = ENGINE.analyze(rgb, skip_vlm=skip_vlm, blur_persons=blur_persons)
            result["source"] = source_label
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, 500)


def main() -> None:
    global ENGINE, DEMO_IMAGES
    DEMO_IMAGES = load_curated_demo_images()
    ENGINE = HybridEngine()
    handler = functools.partial(Handler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    print(f"\nDashboard live at: http://localhost:{PORT}/web/index.html")
    print(f"Loaded {len(DEMO_IMAGES)} demo images from valid/test splits. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()
