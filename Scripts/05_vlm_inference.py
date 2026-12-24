"""
05_vlm_inference.py
-------------------
Runs pretrained BLIP (`Salesforce/blip-image-captioning-base`) automatically
downloaded via Hugging Face Transformers on GPU (float16 for 4 GB VRAM).

For every image in output/02_cep_eval_manifest.csv:
  - Generates an image-grounded caption
  - Computes a keyword-grounded VLM hazard score [0.0, 1.0]
  - Checks for potential hallucinations (object/hazard words claimed by BLIP
    that do not appear in ground-truth ROD classes)
  - Logs inference latency (ms)

Saves:
  - output/05_vlm_predictions.csv
  - output/05_vlm_summary.json
"""

import csv
import json
from pathlib import Path
import time

from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
from transformers import BlipForConditionalGeneration, BlipProcessor

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
MODEL_ID = "Salesforce/blip-image-captioning-base"

# Synonym map from ROD class names to common BLIP caption words
CLASS_SYNONYMS = {
    "Bike": ["bike", "bicycle", "cyclist"],
    "Building": ["building", "house", "wall", "store", "shop", "garage"],
    "Car": ["car", "sedan", "suv", "vehicle", "taxi", "cab", "automobile"],
    "Person": ["person", "man", "woman", "people", "boy", "girl", "pedestrian", "someone"],
    "Stairs": ["stair", "stairs", "staircase", "step", "steps"],
    "Traffic sign": ["sign", "stop sign", "traffic sign", "street sign"],
    "Electrical Pole": ["pole", "utility pole", "light pole", "lamp post", "lamppost", "post"],
    "Road": ["road", "street", "highway", "asphalt", "lane", "pavement", "sidewalk"],
    "Motorcycle": ["motorcycle", "motorbike", "scooter"],
    "Dustbin": ["trash", "bin", "garbage", "dumpster", "dustbin", "waste"],
    "Dog": ["dog", "puppy"],
    "Manhole": ["manhole", "drain", "sewer", "cover", "grate"],
    "Tree": ["tree", "trees", "bush", "forest", "leaves"],
    "Guard rail": ["rail", "railing", "guardrail", "barrier", "fence"],
    "Pedestrian crosswalk": ["crosswalk", "zebra", "crossing"],
    "Truck": ["truck", "van", "pickup", "lorry"],
    "Bus": ["bus", "coach"],
    "Bench": ["bench", "seat"],
    "Traffic Cone": ["cone", "cones", "pylon"],
    "Fire hydrant": ["hydrant"],
    "Traffic Barrel": ["barrel", "drum", "barrier"],
    "Plant Pot": ["pot", "planter", "flower pot", "plant"],
    "Electrical Box": ["electrical box", "utility box", "cabinet", "meter"],
    "Chair": ["chair", "stool", "seat"],
    "Bicycle Rack": ["rack", "bike rack"],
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


def check_hallucination(caption: str, gt_classes_str: str) -> tuple[int, list[str]]:
    """Checks if BLIP explicitly mentions a known ROD hazard/object keyword
    that has NO matching class in the image's ground-truth labels.
    Note: Since ROD only labels 25 classes, this is an approximate groundedness
    proxy (reported clearly as a limitation in our CEP evaluation).
    """
    gt_classes = {c.strip() for c in gt_classes_str.split("|") if c.strip()}
    allowed_words = set()
    for cls in gt_classes:
        allowed_words.update(CLASS_SYNONYMS.get(cls, []))

    low = caption.lower()
    unsupported = []
    for cls, words in CLASS_SYNONYMS.items():
        if cls in gt_classes:
            continue
        if any(w in low for w in words):
            # Avoid double-counting overlapping words like 'vehicle' or 'seat'
            matched = [w for w in words if w in low and w not in allowed_words]
            if matched:
                unsupported.append(cls)
    return (1 if unsupported else 0), sorted(set(unsupported))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "02_cep_eval_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError("Run 02_prepare_dataset.py first.")

    with manifest_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32
    print(f"=== Step 05: Running Pretrained BLIP ({MODEL_ID}) on {device} ({dtype}) ===")

    processor = BlipProcessor.from_pretrained(MODEL_ID)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    model.eval()

    out_rows = []
    latencies = []
    for i, row in enumerate(rows, start=1):
        img_path = ROOT / row["file_path"]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")

        t0 = time.perf_counter()
        inputs = processor(images=rgb, return_tensors="pt").to(device, dtype)
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=30)
        caption = processor.decode(output_ids[0], skip_special_tokens=True).strip()
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(lat_ms)

        vlm_score, matched_words = score_caption(caption)
        vlm_pred = 1 if vlm_score >= 0.50 else 0
        halluc_flag, halluc_classes = check_hallucination(caption, row["gt_classes"])

        out_rows.append(
            {
                "image_id": row["image_id"],
                "split": row["split"],
                "condition": row["condition"],
                "hazard_present": int(row["hazard_present"]),
                "vlm_caption": caption,
                "vlm_hazard_score": vlm_score,
                "vlm_pred": vlm_pred,
                "vlm_keywords": "|".join(matched_words),
                "vlm_hallucination_flag": halluc_flag,
                "vlm_unsupported_classes": "|".join(halluc_classes),
                "vlm_latency_ms": lat_ms,
            }
        )
        if i % 50 == 0 or i == len(rows):
            print(f"  Processed {i}/{len(rows)} images (avg {sum(latencies)/len(latencies):.1f} ms/img)")

    csv_path = OUTPUT_DIR / "05_vlm_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    summary = {"model_id": MODEL_ID, "device": device, "dtype": str(dtype)}
    for split in ("valid", "test"):
        sub = [r for r in out_rows if r["split"] == split]
        y_true = [r["hazard_present"] for r in sub]
        y_pred = [r["vlm_pred"] for r in sub]
        summary[split] = {
            "count": len(sub),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "hallucination_rate": round(sum(r["vlm_hallucination_flag"] for r in sub) / max(len(sub), 1), 4),
            "avg_latency_ms": round(sum(r["vlm_latency_ms"] for r in sub) / max(len(sub), 1), 2),
        }

    sum_path = OUTPUT_DIR / "05_vlm_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Test VLM: P={summary['test']['precision']:.4f} R={summary['test']['recall']:.4f} F1={summary['test']['f1']:.4f} | Halluc={summary['test']['hallucination_rate']:.2%}")
    print(f"Saved: {csv_path}, {sum_path}")


if __name__ == "__main__":
    main()
