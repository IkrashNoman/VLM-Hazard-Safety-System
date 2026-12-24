"""
04_train_best_model.py
----------------------
Trains the winning detector selected in 03_best_config.json on the larger
class-balanced ROD-Dataset split (`large`: 6,000 train / 1,000 valid / 1,000 test)
using GPU + AMP + cosine LR + early stopping + low-light HSV augmentation.

You can override defaults via CLI:
  python Scripts/04_train_best_model.py --data full --epochs 30

Also runs inference on every image in output/02_cep_eval_manifest.csv and saves:
  - output/04_best_model/best.pt
  - output/04_best_model_metrics.json
  - output/04_detector_eval_predictions.csv
"""

import argparse
import csv
import json
from pathlib import Path
import shutil
import time

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
BEST_MODEL_DIR = OUTPUT_DIR / "04_best_model"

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


def compute_f1(p: float, r: float) -> float:
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["subset", "large", "full"], default="large")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_cfg_path = OUTPUT_DIR / "03_best_config.json"
    if not best_cfg_path.exists():
        raise FileNotFoundError("Run 03_compare_detectors.py first to produce output/03_best_config.json")
    best_cfg = json.loads(best_cfg_path.read_text(encoding="utf-8"))

    use_cuda = torch.cuda.is_available()
    if not use_cuda:
        raise RuntimeError("CUDA GPU not available.")
    gpu_name = torch.cuda.get_device_name(0)
    data_yaml = ROOT / "ROD-Dataset" / "prepared" / args.data / "data.yaml"

    print(f"=== Step 04: Training Winning Model '{best_cfg['selected_model']}' on {gpu_name} ===")
    print(f"    dataset={args.data} | epochs={args.epochs} | imgsz={args.imgsz} | batch={args.batch}")

    model = YOLO(best_cfg["weights"])
    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        amp=True,
        workers=2,
        patience=8,
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.45,  # stronger lighting augmentation for low-light robustness
        mosaic=1.0,
        fliplr=0.5,
        project=str(OUTPUT_DIR),
        name="04_best_run",
        exist_ok=True,
        verbose=False,
        plots=True,
    )
    train_sec = round(time.perf_counter() - t0, 1)

    run_dir = OUTPUT_DIR / "04_best_run"
    src_best = run_dir / "weights" / "best.pt"
    dst_best = BEST_MODEL_DIR / "best.pt"
    shutil.copy2(src_best, dst_best)

    # Copy useful training plots if present
    for fname in ("results.png", "confusion_matrix.png", "confusion_matrix_normalized.png", "PR_curve.png"):
        fsrc = run_dir / fname
        if fsrc.exists():
            shutil.copy2(fsrc, BEST_MODEL_DIR / fname)

    best_model = YOLO(str(dst_best))

    # Evaluate on both val and test splits of the prepared dataset
    val_m = best_model.val(data=str(data_yaml), split="val", imgsz=args.imgsz, batch=args.batch, device=0, verbose=False)
    test_m = best_model.val(data=str(data_yaml), split="test", imgsz=args.imgsz, batch=args.batch, device=0, verbose=False)

    summary = {
        "model": best_cfg["selected_model"],
        "weights": best_cfg["weights"],
        "dataset_split_used": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "gpu": gpu_name,
        "train_time_sec": train_sec,
        "best_weights_path": str(dst_best),
        "val_metrics": {
            "precision": round(float(val_m.box.mp), 4),
            "recall": round(float(val_m.box.mr), 4),
            "f1": round(compute_f1(float(val_m.box.mp), float(val_m.box.mr)), 4),
            "mAP50": round(float(val_m.box.map50), 4),
            "mAP50_95": round(float(val_m.box.map), 4),
        },
        "test_metrics": {
            "precision": round(float(test_m.box.mp), 4),
            "recall": round(float(test_m.box.mr), 4),
            "f1": round(compute_f1(float(test_m.box.mp), float(test_m.box.mr)), 4),
            "mAP50": round(float(test_m.box.map50), 4),
            "mAP50_95": round(float(test_m.box.map), 4),
            "inference_ms": round(float(test_m.speed.get("inference", 0.0)), 2),
        },
    }
    metrics_path = OUTPUT_DIR / "04_best_model_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Run inference on shared CEP evaluation manifest (low conf=0.10 so GA can tune thresholds later)
    manifest_path = OUTPUT_DIR / "02_cep_eval_manifest.csv"
    with manifest_path.open("r", encoding="utf-8") as f:
        manifest_rows = list(csv.DictReader(f))

    names = best_model.names
    pred_rows = []
    for row in manifest_rows:
        img_path = ROOT / row["file_path"]
        t1 = time.perf_counter()
        res = best_model.predict(source=str(img_path), imgsz=args.imgsz, conf=0.10, device=0, verbose=False)[0]
        lat_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        boxes = res.boxes
        det_classes = []
        high_conf = 0.0
        med_prominent_conf = 0.0
        max_area = 0.0
        high_count = 0
        med_count = 0
        img_h, img_w = res.orig_shape

        if boxes is not None and len(boxes) > 0:
            for b in boxes:
                cls_id = int(b.cls.item())
                cls_name = names[cls_id]
                conf = float(b.conf.item())
                xyxy = b.xyxy[0].tolist()
                area = max(0.0, (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])) / max(img_w * img_h, 1.0)
                max_area = max(max_area, area)
                det_classes.append(f"{cls_name}:{conf:.2f}:{area:.3f}")

                if cls_name in HIGH_RISK_OBSTACLES:
                    high_count += 1
                    high_conf = max(high_conf, conf)
                elif cls_name in MEDIUM_RISK_OBJECTS:
                    med_count += 1
                    if area >= 0.08:
                        med_prominent_conf = max(med_prominent_conf, conf)

        yolo_hazard_score = round(max(high_conf, med_prominent_conf), 4)
        pred_rows.append(
            {
                "image_id": row["image_id"],
                "split": row["split"],
                "condition": row["condition"],
                "hazard_present": row["hazard_present"],
                "yolo_hazard_score": yolo_hazard_score,
                "yolo_high_risk_conf": round(high_conf, 4),
                "yolo_med_prom_conf": round(med_prominent_conf, 4),
                "yolo_num_detections": len(det_classes),
                "yolo_high_count": high_count,
                "yolo_med_count": med_count,
                "yolo_max_area": round(max_area, 4),
                "yolo_latency_ms": lat_ms,
                "yolo_detections": "|".join(det_classes),
            }
        )

    pred_path = OUTPUT_DIR / "04_detector_eval_predictions.csv"
    with pred_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(pred_rows)

    print(f"\nVal : mAP50={summary['val_metrics']['mAP50']:.4f}, mAP50-95={summary['val_metrics']['mAP50_95']:.4f}, F1={summary['val_metrics']['f1']:.4f}")
    print(f"Test: mAP50={summary['test_metrics']['mAP50']:.4f}, mAP50-95={summary['test_metrics']['mAP50_95']:.4f}, F1={summary['test_metrics']['f1']:.4f}")
    print(f"Saved: {dst_best}, {metrics_path}, {pred_path}")


if __name__ == "__main__":
    main()
