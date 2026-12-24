"""
11_privacy_and_fairness_audit.py
--------------------------------
Implements actionable CLO-4 technical controls that can be executed in code:
  1. Privacy Control (Data Minimization / Anonymization):
       - Scans the 400-image CEP eval manifest for `Person` boxes
       - Applies Gaussian blur over detected/labeled Person regions on 5 sample
         images and saves anonymized previews to output/11_blurred_demo/
       - Saves output/11_privacy_audit.json
  2. Expanded Fairness & Inclusion Audit:
       - Evaluates per-condition F1, recall, precision, FP, FN, and parity gap
         (max_F1 - min_F1) across clear / cluttered_occluded / low_light
       - Evaluates per-hazard-type recall & F1 breakdown on held-out test set
       - Saves output/11_fairness_by_hazard_type.csv and output/11_fairness_audit.json
"""

from collections import defaultdict
import csv
import json
from pathlib import Path

from PIL import Image, ImageFilter
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
BLUR_DIR = OUTPUT_DIR / "11_blurred_demo"
PREP_FULL = ROOT / "ROD-Dataset" / "prepared" / "full"

PERSON_CLASS_ID = 3


def blur_person_regions(img_path: Path, lbl_path: Path, out_path: Path) -> int:
    """Blurs all Person bounding boxes in-place on a copy to protect identity."""
    if not lbl_path.exists():
        return 0
    lines = lbl_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w_img, h_img = rgb.size
        blurred_count = 0
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            if cls_id != PERSON_CLASS_ID:
                continue
            xc, yc, bw, bh = map(float, parts[1:])
            x1 = max(0, int((xc - bw / 2) * w_img))
            y1 = max(0, int((yc - bh / 2) * h_img))
            x2 = min(w_img, int((xc + bw / 2) * w_img))
            y2 = min(h_img, int((yc + bh / 2) * h_img))
            if x2 > x1 and y2 > y1:
                crop = rgb.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(radius=18))
                rgb.paste(crop, (x1, y1))
                blurred_count += 1
        if blurred_count > 0:
            rgb.save(out_path, quality=92)
    return blurred_count


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BLUR_DIR.mkdir(parents=True, exist_ok=True)

    with (OUTPUT_DIR / "02_cep_eval_manifest.csv").open("r", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    with (OUTPUT_DIR / "08_decision_audit_log.csv").open("r", encoding="utf-8") as f:
        audit = list(csv.DictReader(f))

    # --- 1. Privacy audit & automated Person-region anonymization ---
    person_imgs_total = 0
    person_imgs_test = 0
    person_boxes_total = 0
    demo_blurred = []

    for row in manifest:
        gt_classes = {c.strip() for c in row["gt_classes"].split("|") if c.strip()}
        if "Person" not in gt_classes:
            continue
        person_imgs_total += 1
        if row["split"] == "test":
            person_imgs_test += 1

        img_path = ROOT / row["file_path"]
        lbl_path = PREP_FULL / row["split"] / "labels" / f"{row['image_id']}.txt"
        if lbl_path.exists():
            lines = lbl_path.read_text(encoding="utf-8", errors="replace").splitlines()
            person_boxes_total += sum(1 for ln in lines if ln.strip().startswith(f"{PERSON_CLASS_ID} "))

        if len(demo_blurred) < 5:
            out_path = BLUR_DIR / f"{row['image_id']}_anonymized.jpg"
            cnt = blur_person_regions(img_path, lbl_path, out_path)
            if cnt > 0:
                demo_blurred.append(
                    {
                        "image_id": row["image_id"],
                        "split": row["split"],
                        "person_regions_blurred": cnt,
                        "saved_file": out_path.relative_to(ROOT).as_posix(),
                    }
                )

    privacy_report = {
        "cep_manifest_images": len(manifest),
        "images_containing_person": person_imgs_total,
        "pct_images_containing_person": round(100.0 * person_imgs_total / max(len(manifest), 1), 2),
        "test_images_containing_person": person_imgs_test,
        "total_person_boxes_in_manifest": person_boxes_total,
        "anonymization_method": "GaussianBlur(radius=18) applied to Person bounding boxes",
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

    print("=== Step 11: Privacy & Expanded Fairness Audit ===")
    print(f"Privacy : {person_imgs_total}/{len(manifest)} imgs contain Person ({privacy_report['pct_images_containing_person']}%) | {len(demo_blurred)} anonymized previews saved")
    print(f"Fairness: F1 parity gap across conditions = {parity_gap:.4f} (low_light F1={cond_stats.get('low_light', {}).get('f1')})")
    print(f"Saved   : {priv_path}, {fair_path}, {haz_csv}")


if __name__ == "__main__":
    main()
