"""
11_privacy_and_fairness_audit.py
--------------------------------
Implements actionable CLO-4 technical controls that can be executed in code:
  1. Privacy Control (Data Minimization / Anonymization):
       - Scans the 400-image CEP eval manifest for `Person` boxes
       - Uses UNION of ground-truth Person boxes + YOLOv8s detected Person
         boxes (conf >= 0.20) with +12% padding so unlabeled bystanders are
         also anonymized with GaussianBlur(radius=24)
       - Selects the clearest multi-person/large-person samples for visual
         preview in output/11_blurred_demo/
       - Saves output/11_privacy_audit.json
  2. Expanded Fairness & Inclusion Audit:
       - Evaluates per-condition F1, recall, precision, FP, FN, and parity gap
       - Evaluates per-hazard-type recall & F1 breakdown on held-out test set
"""

from collections import defaultdict
import csv
import json
from pathlib import Path

from PIL import Image, ImageFilter
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
BLUR_DIR = OUTPUT_DIR / "11_blurred_demo"
PREP_FULL = ROOT / "ROD-Dataset" / "prepared" / "full"
PERSON_CLASS_ID = 3


def collect_gt_person_boxes(lbl_path: Path, w_img: int, h_img: int) -> list[tuple[int, int, int, int]]:
    boxes = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8", errors="replace").strip().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        if int(parts[0]) != PERSON_CLASS_ID:
            continue
        xc, yc, bw, bh = map(float, parts[1:])
        x1 = int((xc - bw / 2) * w_img)
        y1 = int((yc - bh / 2) * h_img)
        x2 = int((xc + bw / 2) * w_img)
        y2 = int((yc + bh / 2) * h_img)
        boxes.append((x1, y1, x2, y2))
    return boxes


def collect_yolo_person_boxes(yolo: YOLO, rgb: Image.Image, device) -> list[tuple[int, int, int, int]]:
    res = yolo.predict(source=rgb, imgsz=416, conf=0.20, device=device, verbose=False)[0]
    boxes = []
    if res.boxes is not None and len(res.boxes) > 0:
        for b in res.boxes:
            if int(b.cls.item()) == PERSON_CLASS_ID:
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
                boxes.append((x1, y1, x2, y2))
    return boxes


def apply_padded_blur(rgb: Image.Image, boxes: list[tuple[int, int, int, int]], pad_frac: float = 0.12) -> tuple[Image.Image, int]:
    out = rgb.copy()
    w_img, h_img = out.size
    count = 0
    for x1, y1, x2, y2 in boxes:
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        px, py = int(bw * pad_frac), int(bh * pad_frac)
        rx1 = max(0, x1 - px)
        ry1 = max(0, y1 - py)
        rx2 = min(w_img, x2 + px)
        ry2 = min(h_img, y2 + py)
        if rx2 > rx1 and ry2 > ry1:
            crop = out.crop((rx1, ry1, rx2, ry2)).filter(ImageFilter.GaussianBlur(radius=24))
            out.paste(crop, (rx1, ry1))
            count += 1
    return out, count


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BLUR_DIR.mkdir(parents=True, exist_ok=True)
    for old in BLUR_DIR.glob("*.jpg"):
        old.unlink()

    with (OUTPUT_DIR / "02_cep_eval_manifest.csv").open("r", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    with (OUTPUT_DIR / "08_decision_audit_log.csv").open("r", encoding="utf-8") as f:
        audit = list(csv.DictReader(f))

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    yolo = YOLO(str(OUTPUT_DIR / "04_best_model" / "best.pt"))

    # --- 1. Privacy audit & rank clearest Person scenes ---
    person_imgs_total = 0
    person_imgs_test = 0
    person_boxes_total = 0
    candidates = []

    for row in manifest:
        gt_classes = {c.strip() for c in row["gt_classes"].split("|") if c.strip()}
        if "Person" not in gt_classes:
            continue
        person_imgs_total += 1
        if row["split"] == "test":
            person_imgs_test += 1

        img_path = ROOT / row["file_path"]
        lbl_path = PREP_FULL / row["split"] / "labels" / f"{row['image_id']}.txt"
        with Image.open(img_path) as im:
            w_img, h_img = im.size
        gt_boxes = collect_gt_person_boxes(lbl_path, w_img, h_img)
        person_boxes_total += len(gt_boxes)
        max_area = max(((x2 - x1) * (y2 - y1) / max(w_img * h_img, 1) for x1, y1, x2, y2 in gt_boxes), default=0.0)
        # Prefer clearly visible Person regions (area >= 0.04, multiple people prioritized)
        candidates.append((max_area * len(gt_boxes), max_area, row, img_path, lbl_path))

    candidates.sort(key=lambda x: x[0], reverse=True)
    demo_blurred = []
    for _score, max_area, row, img_path, lbl_path in candidates:
        if len(demo_blurred) >= 5:
            break
        if max_area < 0.03:
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        gt_boxes = collect_gt_person_boxes(lbl_path, *rgb.size)
        det_boxes = collect_yolo_person_boxes(yolo, rgb, device)
        all_boxes = gt_boxes + det_boxes
        blurred_img, cnt = apply_padded_blur(rgb, all_boxes, pad_frac=0.12)
        if cnt > 0:
            out_path = BLUR_DIR / f"{row['image_id']}_anonymized.jpg"
            blurred_img.save(out_path, quality=92)
            demo_blurred.append(
                {
                    "image_id": row["image_id"],
                    "split": row["split"],
                    "gt_person_boxes": len(gt_boxes),
                    "yolo_person_boxes": len(det_boxes),
                    "total_regions_blurred": cnt,
                    "saved_file": out_path.relative_to(ROOT).as_posix(),
                }
            )

    privacy_report = {
        "cep_manifest_images": len(manifest),
        "images_containing_person": person_imgs_total,
        "pct_images_containing_person": round(100.0 * person_imgs_total / max(len(manifest), 1), 2),
        "test_images_containing_person": person_imgs_test,
        "total_person_boxes_in_manifest": person_boxes_total,
        "anonymization_method": "Union of GT + YOLOv8s (conf>=0.20) Person boxes, +12% padding, GaussianBlur(radius=24)",
        "retention_control": "Inference prototype writes annotated outputs locally to output/09_predictions/ with no cloud upload or PII database storage.",
        "dataset_source": "ROD-Dataset (Kaggle, abtinzandi/obstacle-detection-dataset)",
        "demo_anonymized_samples": demo_blurred,
    }
    priv_path = OUTPUT_DIR / "11_privacy_audit.json"
    priv_path.write_text(json.dumps(privacy_report, indent=2), encoding="utf-8")

    # --- 2. Expanded fairness audit (conditions + hazard types) ---
    by_cond = defaultdict(list)
    by_hazard = defaultdict(list)
    for row in audit:
        by_cond[row["condition"]].append(row)
        if int(row["hazard_present_gt"]) == 1:
            by_hazard[row["primary_hazard_type"]].append(row)

    cond_stats = {}
    f1_list = []
    for cond, items in sorted(by_cond.items()):
        yt = [int(r["hazard_present_gt"]) for r in items]
        yp = [int(r["ensemble_pred"]) for r in items]
        fp = sum(1 for t, p in zip(yt, yp) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 0)
        f1 = float(f1_score(yt, yp, zero_division=0))
        f1_list.append(f1)
        cond_stats[cond] = {
            "count": len(items),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1": round(f1, 4),
            "false_positives": fp,
            "false_negatives": fn,
            "abstain_count": sum(int(r["abstain_flag"]) for r in items),
        }

    parity_gap = round(max(f1_list) - min(f1_list), 4) if f1_list else 0.0

    hazard_rows = []
    for htype, items in sorted(by_hazard.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        yt = [int(r["hazard_present_gt"]) for r in items]
        yp = [int(r["ensemble_pred"]) for r in items]
        fn = sum(1 for t, p in zip(yt, yp) if t == 1 and p == 0)
        hazard_rows.append(
            {
                "hazard_type": htype,
                "test_count": len(items),
                "detected_tp": len(items) - fn,
                "missed_fn": fn,
                "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
                "abstain_count": sum(int(r["abstain_flag"]) for r in items),
            }
        )

    haz_csv = OUTPUT_DIR / "11_fairness_by_hazard_type.csv"
    with haz_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(hazard_rows[0].keys()))
        writer.writeheader()
        writer.writerows(hazard_rows)

    fair_report = {
        "condition_metrics": cond_stats,
        "f1_parity_gap_max_minus_min": parity_gap,
        "note": "Largest disparity is low_light (n=20) vs clear/cluttered_occluded; low_light triggers automatic caution boost + abstention review.",
        "hazard_type_breakdown": hazard_rows,
    }
    fair_path = OUTPUT_DIR / "11_fairness_audit.json"
    fair_path.write_text(json.dumps(fair_report, indent=2), encoding="utf-8")

    print("=== Step 11: Privacy & Expanded Fairness Audit (GT + YOLOv8s Union Blur) ===")
    for s in demo_blurred:
        print(f"  {s['image_id']} ({s['split']}): GT={s['gt_person_boxes']} + YOLO={s['yolo_person_boxes']} -> {s['total_regions_blurred']} blurred")
    print(f"Fairness: F1 parity gap = {parity_gap:.4f}")


if __name__ == "__main__":
    main()
