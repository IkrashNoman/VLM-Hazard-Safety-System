"""
02_prepare_dataset.py
---------------------
Prepares clean YOLO datasets from ROD-Dataset:
  1. Converts polygon segmentation labels (`cls x1 y1 x2 y2 ...`) to tight
     5-column YOLO bounding boxes (`cls xc yc w h`).
  2. Fixes the class-name typo "Teraffic Barrel" -> "Traffic Barrel".
  3. Builds three prepared layouts using NTFS hardlinks (fast, zero extra disk):
       - ROD-Dataset/prepared/full/    (all 24,326 converted images)
       - ROD-Dataset/prepared/large/   (6,000 train / 1,000 valid / 1,000 test, class-balanced)
       - ROD-Dataset/prepared/subset/  (2,500 train /   500 valid /   500 test, class-balanced)
  4. Builds output/02_cep_eval_manifest.csv (shared held-out valid + test set
     for evaluating ALL 4 AI paradigms fairly, tagged with visual condition:
     clear / low_light / cluttered_occluded, and binary hazard_present ground truth).
"""

from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import random
import shutil

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "ROD-Dataset" / "dataset"
PREP_DIR = ROOT / "ROD-Dataset" / "prepared"
OUTPUT_DIR = ROOT / "output"
SPLITS = ("train", "valid", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42

# Typo-fixed class names matching ROD-Dataset IDs 0..24
CLEAN_NAMES = [
    "Bike",
    "Building",
    "Car",
    "Person",
    "Stairs",
    "Traffic sign",
    "Electrical Pole",
    "Road",
    "Motorcycle",
    "Dustbin",
    "Dog",
    "Manhole",
    "Tree",
    "Guard rail",
    "Pedestrian crosswalk",
    "Truck",
    "Bus",
    "Bench",
    "Traffic Cone",
    "Fire hydrant",
    "Traffic Barrel",
    "Plant Pot",
    "Electrical Box",
    "Chair",
    "Bicycle Rack",
]

# Risk tiers for public-safety hazard framing (aligned with AI_CEP.pdf)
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
LOW_RISK_CONTEXT = {
    "Building",
    "Road",
    "Tree",
    "Pedestrian crosswalk",
    "Traffic sign",
    "Person",
    "Dog",
}


def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def convert_label_file(src_lbl: Path, dst_lbl: Path) -> tuple[list[tuple[int, float, float, float, float]], int, int]:
    """Converts bbox or polygon lines into clean YOLO bbox lines.
    Returns (boxes, num_bbox_lines, num_polygon_converted).
    """
    text = src_lbl.read_text(encoding="utf-8", errors="replace").strip()
    boxes = []
    n_bbox = 0
    n_poly = 0
    out_lines = []

    if text:
        for line in text.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(parts[0])
                coords = list(map(float, parts[1:]))
            except ValueError:
                continue
            if not (0 <= cls_id < len(CLEAN_NAMES)):
                continue

            if len(coords) == 4:
                xc, yc, w, h = coords
                if 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0:
                    boxes.append((cls_id, xc, yc, w, h))
                    out_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                    n_bbox += 1
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                xs = coords[0::2]
                ys = coords[1::2]
                x_min = max(0.0, min(xs))
                x_max = min(1.0, max(xs))
                y_min = max(0.0, min(ys))
                y_max = min(1.0, max(ys))
                w = x_max - x_min
                h = y_max - y_min
                if w > 0.0 and h > 0.0:
                    xc = (x_min + x_max) / 2.0
                    yc = (y_min + y_max) / 2.0
                    boxes.append((cls_id, xc, yc, w, h))
                    out_lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
                    n_poly += 1

    dst_lbl.write_text("\n".join(out_lines), encoding="utf-8")
    return boxes, n_bbox, n_poly


def write_data_yaml(target_dir: Path) -> None:
    yaml_text = (
        f"path: {target_dir.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(CLEAN_NAMES)}\n"
        f"names: {CLEAN_NAMES}\n"
    )
    (target_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")


def balanced_select(records: list[dict], target_n: int, rng: random.Random) -> list[dict]:
    """Class-balanced round-robin sampling favoring rarer classes first."""
    if len(records) <= target_n:
        return list(records)

    class_to_items: dict[int, list[dict]] = defaultdict(list)
    empty_items = []
    for rec in records:
        if not rec["classes"]:
            empty_items.append(rec)
        else:
            for c in set(rec["classes"]):
                class_to_items[c].append(rec)

    for c in class_to_items:
        rng.shuffle(class_to_items[c])
    rng.shuffle(empty_items)

    # Sort classes from rarest to most common so rare hazards get full coverage
    ordered_classes = sorted(class_to_items.keys(), key=lambda c: len(class_to_items[c]))
    selected = []
    selected_ids = set()
    pointers = {c: 0 for c in ordered_classes}

    while len(selected) < target_n:
        added_any = False
        for c in ordered_classes:
            items = class_to_items[c]
            while pointers[c] < len(items) and items[pointers[c]]["stem"] in selected_ids:
                pointers[c] += 1
            if pointers[c] < len(items):
                rec = items[pointers[c]]
                pointers[c] += 1
                selected.append(rec)
                selected_ids.add(rec["stem"])
                added_any = True
                if len(selected) >= target_n:
                    break
        if not added_any:
            break

    # Include a small fraction of empty/background images if space remains
    for rec in empty_items:
        if len(selected) >= target_n:
            break
        if rec["stem"] not in selected_ids:
            selected.append(rec)
            selected_ids.add(rec["stem"])

    return selected


def compute_brightness(img_path: Path) -> float:
    with Image.open(img_path) as im:
        gray = im.convert("L").resize((64, 64))
        return round(float(ImageStat.Stat(gray).mean[0]), 2)


def determine_condition(brightness: float, num_boxes: int, max_box_area: float) -> str:
    if brightness < 85.0:
        return "low_light"
    if num_boxes >= 4 or (num_boxes >= 2 and max_box_area >= 0.35):
        return "cluttered_occluded"
    return "clear"


def determine_hazard_ground_truth(boxes: list[tuple[int, float, float, float, float]]) -> tuple[int, str, str]:
    """Defines clear public-safety hazard ground truth for CEP binary evaluation.
    Returns (hazard_present, primary_hazard_type, risk_tier).
    """
    if not boxes:
        return 0, "none", "safe"

    high_boxes = []
    med_boxes = []
    for cls_id, _xc, _yc, w, h in boxes:
        name = CLEAN_NAMES[cls_id]
        area = w * h
        if name in HIGH_RISK_OBSTACLES:
            high_boxes.append((area, name))
        elif name in MEDIUM_RISK_OBJECTS:
            med_boxes.append((area, name))

    if high_boxes:
        high_boxes.sort(reverse=True)
        return 1, high_boxes[0][1], "high"

    # Medium-risk objects count as active walkway/collision hazards when prominent (close)
    prominent_med = [(a, n) for a, n in med_boxes if a >= 0.08]
    if prominent_med:
        prominent_med.sort(reverse=True)
        return 1, prominent_med[0][1], "medium"

    return 0, "none", "low_or_context"


def build_split_subset(name: str, selected_by_split: dict[str, list[dict]]) -> None:
    target_root = PREP_DIR / name
    for split, recs in selected_by_split.items():
        img_out = target_root / split / "images"
        lbl_out = target_root / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        for rec in recs:
            link_or_copy(rec["full_img"], img_out / rec["full_img"].name)
            link_or_copy(rec["full_lbl"], lbl_out / rec["full_lbl"].name)
    write_data_yaml(target_root)


def main() -> None:
    rng = random.Random(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    full_dir = PREP_DIR / "full"

    total_bbox_kept = 0
    total_poly_converted = 0
    all_records: dict[str, list[dict]] = {}

    print("=== Step 02: Preparing clean ROD-Dataset (polygon -> bbox) ===")
    for split in SPLITS:
        src_img_dir = SRC_DIR / split / "images"
        src_lbl_dir = SRC_DIR / split / "labels"
        dst_img_dir = full_dir / split / "images"
        dst_lbl_dir = full_dir / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        images = {
            p.stem: p
            for p in src_img_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        }

        split_recs = []
        split_bbox = 0
        split_poly = 0
        for stem, src_img in sorted(images.items()):
            src_lbl = src_lbl_dir / f"{stem}.txt"
            if not src_lbl.exists():
                continue
            dst_img = dst_img_dir / src_img.name
            dst_lbl = dst_lbl_dir / f"{stem}.txt"

            link_or_copy(src_img, dst_img)
            boxes, n_bbox, n_poly = convert_label_file(src_lbl, dst_lbl)
            split_bbox += n_bbox
            split_poly += n_poly

            split_recs.append(
                {
                    "split": split,
                    "stem": stem,
                    "full_img": dst_img,
                    "full_lbl": dst_lbl,
                    "classes": [b[0] for b in boxes],
                    "boxes": boxes,
                }
            )

        total_bbox_kept += split_bbox
        total_poly_converted += split_poly
        all_records[split] = split_recs
        print(
            f"  {split:5s}: {len(split_recs):5d} imgs | "
            f"kept_bbox={split_bbox:5d} | poly_converted={split_poly:5d}"
        )

    write_data_yaml(full_dir)

    # Create fast comparison subset and larger training split
    subset_sel = {
        "train": balanced_select(all_records["train"], 2500, rng),
        "valid": balanced_select(all_records["valid"], 500, rng),
        "test": balanced_select(all_records["test"], 500, rng),
    }
    build_split_subset("subset", subset_sel)

    large_sel = {
        "train": balanced_select(all_records["train"], 6000, rng),
        "valid": balanced_select(all_records["valid"], 1000, rng),
        "test": balanced_select(all_records["test"], 1000, rng),
    }
    build_split_subset("large", large_sel)

    # Build shared CEP evaluation manifest (200 valid + 200 test, balanced hazard/safe)
    manifest_rows = []
    manifest_stats = {"valid": Counter(), "test": Counter(), "conditions": Counter()}

    for split in ("valid", "test"):
        candidates = list(subset_sel[split])
        rng.shuffle(candidates)

        pos_pool = []
        neg_pool = []
        for rec in candidates:
            haz, h_type, tier = determine_hazard_ground_truth(rec["boxes"])
            item = (rec, haz, h_type, tier)
            if haz == 1:
                pos_pool.append(item)
            else:
                neg_pool.append(item)

        target_half = 100
        chosen = pos_pool[:target_half] + neg_pool[:target_half]
        if len(chosen) < 200:
            # Top up from remaining pool if one class is slightly smaller
            used = {x[0]["stem"] for x in chosen}
            extras = [x for x in (pos_pool + neg_pool) if x[0]["stem"] not in used]
            chosen.extend(extras[: 200 - len(chosen)])

        for rec, haz, h_type, tier in chosen:
            brightness = compute_brightness(rec["full_img"])
            num_boxes = len(rec["boxes"])
            max_area = round(max((b[3] * b[4] for b in rec["boxes"]), default=0.0), 4)
            condition = determine_condition(brightness, num_boxes, max_area)
            gt_classes = sorted({CLEAN_NAMES[c] for c in rec["classes"]})

            manifest_stats[split][f"hazard_{haz}"] += 1
            manifest_stats["conditions"][f"{split}_{condition}"] += 1

            manifest_rows.append(
                {
                    "image_id": rec["stem"],
                    "split": split,
                    "file_path": rec["full_img"].relative_to(ROOT).as_posix(),
                    "hazard_present": haz,
                    "primary_hazard_type": h_type,
                    "risk_tier": tier,
                    "gt_classes": "|".join(gt_classes),
                    "gt_num_boxes": num_boxes,
                    "gt_max_box_area": max_area,
                    "brightness": brightness,
                    "condition": condition,
                    "question": "Is there a safety hazard or walkway obstacle in this public environment?",
                    "source_license": "ROD-Dataset (Kaggle, abtinzandi/obstacle-detection-dataset)",
                }
            )

    manifest_path = OUTPUT_DIR / "02_cep_eval_manifest.csv"
    fieldnames = list(manifest_rows[0].keys())
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    report = {
        "total_images_full": sum(len(v) for v in all_records.values()),
        "total_bbox_kept": total_bbox_kept,
        "total_polygon_converted": total_poly_converted,
        "subset_counts": {k: len(v) for k, v in subset_sel.items()},
        "large_counts": {k: len(v) for k, v in large_sel.items()},
        "cep_manifest_total": len(manifest_rows),
        "cep_manifest_valid_balance": dict(manifest_stats["valid"]),
        "cep_manifest_test_balance": dict(manifest_stats["test"]),
        "cep_manifest_conditions": dict(manifest_stats["conditions"]),
        "clean_classes": CLEAN_NAMES,
    }
    report_path = OUTPUT_DIR / "02_dataset_prep_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Total kept bbox={total_bbox_kept}, polygon->bbox converted={total_poly_converted}")
    print(f"Subset counts: {report['subset_counts']}")
    print(f"Large counts : {report['large_counts']}")
    print(f"CEP manifest : {len(manifest_rows)} rows -> {manifest_path}")
    print(f"Saved report : {report_path}")


if __name__ == "__main__":
    main()
