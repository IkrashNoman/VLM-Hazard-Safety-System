"""
09_predict_hazard.py
--------------------
Applies the best method from our CEP evaluation:
  GA-tuned Hybrid Responsible AI Pipeline
    Image + question
      -> YOLOv8s object detector (output/04_best_model/best.pt)
      -> Pretrained BLIP captioner (Salesforce/blip-image-captioning-base)
      -> Interpretable IF-THEN symbolic safety rules
      -> GA-optimized weighted fusion (from valid split only)
      -> Ethical safeguards (uncertainty abstention + low-light conflict check
         + human-in-the-loop escalation recommendation)

Usage:
  # Run on a single image:
  python Scripts/09_predict_hazard.py --image path/to/image.jpg

  # Run on a curated demo batch from the held-out test set (default):
  python Scripts/09_predict_hazard.py --demo

Saves annotated images + traceable JSON decision log to output/09_predictions/.
"""

import argparse
import csv
import json
from pathlib import Path
import time

from PIL import Image, ImageFilter, ImageStat
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
PRED_OUT_DIR = OUTPUT_DIR / "09_predictions"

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


def compute_brightness(img_path: Path) -> float:
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((64, 64))
        return round(float(ImageStat.Stat(gray).mean[0]), 2)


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
                "Insufficient/conflicting evidence in low-light conditions. "
                "Do NOT rely on automation; escalate this image for manual human safety inspection."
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


def select_demo_images() -> list[dict]:
    """Picks 6 diverse images from held-out test set (2 clear, 2 cluttered, 2 low_light),
    prioritizing any abstained/failure edge case so the prototype demonstrates safeguards too.
    """
    audit_path = OUTPUT_DIR / "08_decision_audit_log.csv"
    manifest_path = OUTPUT_DIR / "02_cep_eval_manifest.csv"

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    with audit_path.open("r", encoding="utf-8") as f:
        audit = list(csv.DictReader(f))

    picked = []
    used = set()
    # Include any abstained test case first
    for row in audit:
        if row["abstain_flag"] == "1" and row["image_id"] in manifest:
            picked.append(manifest[row["image_id"]])
            used.add(row["image_id"])
            if len(picked) >= 1:
                break

    for cond in ("low_light", "cluttered_occluded", "clear"):
        target = 2
        count_cond = sum(1 for p in picked if p["condition"] == cond)
        for row in audit:
            if count_cond >= target:
                break
            img_id = row["image_id"]
            if img_id in used or row["condition"] != cond:
                continue
            picked.append(manifest[img_id])
            used.add(img_id)
            count_cond += 1
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None, help="Path to a single image")
    parser.add_argument("--question", type=str, default="Is there a safety hazard or walkway obstacle?")
    parser.add_argument("--demo", action="store_true", help="Run on 6 diverse held-out test images")
    args = parser.parse_args()

    PRED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    best_pt = OUTPUT_DIR / "04_best_model" / "best.pt"
    ga_path = OUTPUT_DIR / "07_ga_best_params.json"

    ga = json.loads(ga_path.read_text(encoding="utf-8"))
    gp = ga["best_params"]
    w_yolo, w_vlm, w_sym = gp["w_yolo"], gp["w_vlm"], gp["w_symbolic"]
    w_sum = w_yolo + w_vlm + w_sym
    d_th = gp["decision_thresh"]
    ll_boost = gp["low_light_boost"]
    abs_margin = gp["abstain_margin"]

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32
    print(f"=== Step 09: Best Hybrid Responsible AI Pipeline ({device}) ===")

    yolo = YOLO(str(best_pt))
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base", torch_dtype=dtype
    ).to(device)
    blip.eval()

    if args.image:
        targets = [{"image_id": Path(args.image).stem, "file_path": args.image, "condition": "user_input", "hazard_present": "unknown"}]
    else:
        targets = select_demo_images()

    results = []
    for item in targets:
        img_path = Path(item["file_path"])
        if not img_path.is_absolute():
            img_path = ROOT / img_path

        brightness = compute_brightness(img_path)
        t0 = time.perf_counter()

        # 1. Neural Detector (YOLOv8s)
        det = yolo.predict(source=str(img_path), imgsz=416, conf=0.10, device=0 if use_cuda else "cpu", verbose=False)[0]
        img_h, img_w = det.orig_shape
        high_conf, med_prom_conf, max_area = 0.0, 0.0, 0.0
        det_summary = []
        num_det = 0

        if det.boxes is not None and len(det.boxes) > 0:
            num_det = len(det.boxes)
            for b in det.boxes:
                cname = yolo.names[int(b.cls.item())]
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

        # 2. Pretrained VLM (BLIP)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        inputs = processor(images=rgb, return_tensors="pt").to(device, dtype)
        with torch.no_grad():
            out_ids = blip.generate(**inputs, max_new_tokens=30)
        caption = processor.decode(out_ids[0], skip_special_tokens=True).strip()
        vlm_score, vlm_keywords = score_caption(caption)

        # 3. Symbolic Rules
        sym_score, triggered_rules = evaluate_symbolic_rules(
            high_conf, med_prom_conf, max_area, num_det, brightness
        )

        # 4. GA-Weighted Hybrid Fusion
        raw = (w_yolo * yolo_score + w_vlm * vlm_score + w_sym * sym_score) / w_sum
        is_ll = brightness < 85.0
        final_score = round(min(1.0, max(0.0, raw + (ll_boost if (is_ll and raw > 0.15) else 0.0))), 4)
        pred = 1 if final_score >= d_th else 0

        # 5. Ethical Safeguards (abstention + human-in-the-loop)
        conflict = abs(yolo_score - vlm_score) >= 0.55
        uncertain = abs(final_score - d_th) < abs_margin
        if uncertain or (is_ll and conflict):
            decision = "ABSTAIN_HUMAN_REVIEW"
        elif pred == 1:
            decision = "FLAG_HAZARD_HUMAN_CONFIRM"
        else:
            decision = "NO_HAZARD_DETECTED"

        recommendation = build_recommendation(decision, det_summary, brightness)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Save annotated detection image with Person regions blurred for privacy
        annotated_path = PRED_OUT_DIR / f"{item['image_id']}_annotated.jpg"
        plotted_rgb = Image.fromarray(det.plot()[:, :, ::-1])
        if det.boxes is not None and len(det.boxes) > 0:
            pw, ph = plotted_rgb.size
            for b in det.boxes:
                if yolo.names[int(b.cls.item())] == "Person" and float(b.conf.item()) >= 0.20:
                    x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                    px, py = int((x2 - x1) * 0.12), int((y2 - y1) * 0.12)
                    rx1, ry1 = max(0, x1 - px), max(0, y1 - py)
                    rx2, ry2 = min(pw, x2 + px), min(ph, y2 + py)
                    if rx2 > rx1 and ry2 > ry1:
                        crop = plotted_rgb.crop((rx1, ry1, rx2, ry2)).filter(ImageFilter.GaussianBlur(radius=24))
                        plotted_rgb.paste(crop, (rx1, ry1))
        plotted_rgb.save(annotated_path, quality=92)

        rec = {
            "image_id": item["image_id"],
            "condition": item.get("condition", "unknown"),
            "ground_truth_hazard": item.get("hazard_present", "unknown"),
            "question": args.question,
            "brightness": brightness,
            "yolo_score": yolo_score,
            "vlm_score": vlm_score,
            "symbolic_score": sym_score,
            "ensemble_score": final_score,
            "decision": decision,
            "recommendation": recommendation,
            "vlm_caption": caption,
            "vlm_keywords": vlm_keywords,
            "detections": det_summary,
            "triggered_rules": triggered_rules,
            "latency_ms": total_ms,
            "annotated_image": str(annotated_path.relative_to(ROOT).as_posix()),
        }
        results.append(rec)
        print(
            f"  [{item['image_id']}] cond={rec['condition']:18s} | "
            f"score={final_score:.3f} | {decision} | {total_ms:.0f}ms | \"{caption}\""
        )

    out_json = PRED_OUT_DIR / "09_hybrid_decisions.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} annotated images + {out_json}")


if __name__ == "__main__":
    main()
