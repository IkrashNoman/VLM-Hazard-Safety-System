"""
01_checking_dataset.py
----------------------
Validates the ROD-Dataset (YOLO format) without requiring external packages:
  - Verifies train / valid / test folders and image-label pairing
  - Checks for zero-byte files, empty label files, malformed YOLO rows,
    out-of-range class IDs, and out-of-range bounding box coordinates
  - Computes per-split class distribution, bounding-box count statistics,
    and flags severely imbalanced classes (and label typos)
  - Writes structured reports to output/
"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "ROD-Dataset" / "dataset"
OUTPUT_DIR = ROOT / "output"
SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_data_yaml_names(yaml_path: Path) -> list[str]:
    """Minimal parser for the single-line `names: [...]` field in data.yaml."""
    text = yaml_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            raw = stripped.split("names:", 1)[1].strip()
            # Convert single-quoted YAML list into valid JSON array
            if raw.startswith("[") and raw.endswith("]"):
                items = [item.strip().strip("'\"") for item in raw[1:-1].split(",")]
                return items
    raise ValueError(f"Could not parse class names from {yaml_path}")


def check_split(split: str, num_classes: int) -> dict:
    img_dir = DATASET_DIR / split / "images"
    lbl_dir = DATASET_DIR / split / "labels"

    images = {
        p.stem: p
        for p in img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    labels = {
        p.stem: p
        for p in lbl_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".txt"
    }

    missing_labels = sorted(set(images) - set(labels))
    missing_images = sorted(set(labels) - set(images))

    zero_byte_images = [p.name for p in images.values() if p.stat().st_size == 0]
    empty_labels = 0
    malformed_lines = []
    invalid_class_ids = 0
    invalid_bbox_coords = 0
    class_counts = Counter()
    total_boxes = 0
    boxes_per_image = []
    multi_class_images = 0

    for stem, lbl_path in labels.items():
        content = lbl_path.read_text(encoding="utf-8", errors="replace").strip()
        if not content:
            empty_labels += 1
            boxes_per_image.append(0)
            continue

        img_classes = set()
        img_boxes = 0
        for line_no, line in enumerate(content.splitlines(), start=1):
            parts = line.strip().split()
            if len(parts) != 5:
                if len(malformed_lines) < 20:
                    malformed_lines.append(f"{split}/{lbl_path.name}:{line_no}")
                continue
            try:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:])
            except ValueError:
                if len(malformed_lines) < 20:
                    malformed_lines.append(f"{split}/{lbl_path.name}:{line_no}")
                continue

            if not (0 <= cls_id < num_classes):
                invalid_class_ids += 1
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                invalid_bbox_coords += 1

            class_counts[cls_id] += 1
            img_classes.add(cls_id)
            img_boxes += 1
            total_boxes += 1

        boxes_per_image.append(img_boxes)
        if len(img_classes) > 1:
            multi_class_images += 1

    avg_boxes = round(total_boxes / max(len(labels), 1), 2)
    max_boxes = max(boxes_per_image) if boxes_per_image else 0

    return {
        "split": split,
        "num_images": len(images),
        "num_labels": len(labels),
        "missing_labels_count": len(missing_labels),
        "missing_images_count": len(missing_images),
        "zero_byte_images_count": len(zero_byte_images),
        "empty_labels_count": empty_labels,
        "malformed_lines_count": len(malformed_lines),
        "malformed_examples": malformed_lines,
        "invalid_class_ids": invalid_class_ids,
        "invalid_bbox_coords": invalid_bbox_coords,
        "total_boxes": total_boxes,
        "avg_boxes_per_image": avg_boxes,
        "max_boxes_per_image": max_boxes,
        "multi_class_images": multi_class_images,
        "class_counts": dict(class_counts),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    yaml_path = DATASET_DIR / "data.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing {yaml_path}")

    class_names = parse_data_yaml_names(yaml_path)
    num_classes = len(class_names)

    split_reports = {}
    totals_by_class = defaultdict(int)
    total_images = 0
    total_boxes = 0

    for split in SPLITS:
        rep = check_split(split, num_classes)
        split_reports[split] = rep
        total_images += rep["num_images"]
        total_boxes += rep["total_boxes"]
        for cls_id, cnt in rep["class_counts"].items():
            totals_by_class[cls_id] += cnt

    # Write class distribution CSV to output/
    csv_path = OUTPUT_DIR / "01_class_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "train", "valid", "test", "total", "pct_of_boxes"])
        for cls_id, name in enumerate(class_names):
            tr = split_reports["train"]["class_counts"].get(cls_id, 0)
            va = split_reports["valid"]["class_counts"].get(cls_id, 0)
            te = split_reports["test"]["class_counts"].get(cls_id, 0)
            tot = tr + va + te
            pct = round(100.0 * tot / max(total_boxes, 1), 2)
            writer.writerow([cls_id, name, tr, va, te, tot, pct])

    min_cls = min(range(num_classes), key=lambda i: totals_by_class[i])
    max_cls = max(range(num_classes), key=lambda i: totals_by_class[i])
    imbalance_ratio = round(
        totals_by_class[max_cls] / max(totals_by_class[min_cls], 1), 2
    )

    summary = {
        "dataset_path": str(DATASET_DIR),
        "num_classes": num_classes,
        "class_names": class_names,
        "total_images": total_images,
        "total_boxes": total_boxes,
        "split_ratios_pct": {
            s: round(100.0 * split_reports[s]["num_images"] / max(total_images, 1), 2)
            for s in SPLITS
        },
        "imbalance": {
            "most_common": {"id": max_cls, "name": class_names[max_cls], "count": totals_by_class[max_cls]},
            "least_common": {"id": min_cls, "name": class_names[min_cls], "count": totals_by_class[min_cls]},
            "ratio_max_to_min": imbalance_ratio,
        },
        "splits": split_reports,
    }

    report_path = OUTPUT_DIR / "01_dataset_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Console summary
    print("=== ROD-Dataset Integrity & Distribution Check ===")
    print(f"Classes: {num_classes} | Total images: {total_images} | Total boxes: {total_boxes}")
    for s in SPLITS:
        r = split_reports[s]
        pct = summary["split_ratios_pct"][s]
        print(
            f"  {s:5s}: {r['num_images']:5d} imgs ({pct:5.2f}%) | "
            f"{r['total_boxes']:5d} boxes (avg {r['avg_boxes_per_image']}/img) | "
            f"empty={r['empty_labels_count']} | missing_lbl={r['missing_labels_count']} | "
            f"bad_lines={r['malformed_lines_count']} | bad_cls={r['invalid_class_ids']} | "
            f"bad_bbox={r['invalid_bbox_coords']} | zero_byte={r['zero_byte_images_count']}"
        )
    print(
        f"Imbalance: max='{class_names[max_cls]}' ({totals_by_class[max_cls]}) vs "
        f"min='{class_names[min_cls]}' ({totals_by_class[min_cls]}) -> ratio {imbalance_ratio}:1"
    )
    print(f"Saved: {report_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
