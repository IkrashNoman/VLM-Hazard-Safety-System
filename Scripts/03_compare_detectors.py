"""
03_compare_detectors.py
-----------------------
Fast GPU benchmark comparing lightweight pretrained YOLO architectures on the
balanced ROD-Dataset subset (2,500 train / 500 valid) for a 4 GB VRAM GPU
(NVIDIA Quadro T1000):
  - yolov8n.pt  (fast nano baseline)
  - yolo11n.pt  (modern nano architecture)
  - yolov8s.pt  (higher-capacity small model)

Saves:
  - output/03_detector_comparison.csv
  - output/03_detector_comparison.png
  - output/03_best_config.json
"""

import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SUBSET_YAML = ROOT / "ROD-Dataset" / "prepared" / "subset" / "data.yaml"
OUTPUT_DIR = ROOT / "output"
RUNS_DIR = OUTPUT_DIR / "03_compare_runs"

MODELS = [
    {"name": "yolov8n", "weights": "yolov8n.pt", "batch": 8, "imgsz": 416},
    {"name": "yolo11n", "weights": "yolo11n.pt", "batch": 8, "imgsz": 416},
    {"name": "yolov8s", "weights": "yolov8s.pt", "batch": 8, "imgsz": 416},
]
EPOCHS = 10


def compute_f1(p: float, r: float) -> float:
    return (2 * p * r / (p + r)) if (p + r) > 0 else 0.0


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"=== Step 03: Comparing Detectors on {gpu_name} (device={device}) ===")
    if not use_cuda:
        raise RuntimeError("CUDA GPU not available. Please install CUDA-enabled PyTorch.")

    results_rows = []
    for cfg in MODELS:
        print(f"\n--- Training {cfg['name']} ({EPOCHS} epochs, imgsz={cfg['imgsz']}, batch={cfg['batch']}) ---")
        model = YOLO(cfg["weights"])
        t0 = time.perf_counter()
        model.train(
            data=str(SUBSET_YAML),
            epochs=EPOCHS,
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            device=device,
            amp=True,
            workers=2,
            patience=5,
            cos_lr=True,
            hsv_v=0.4,  # low-light robustness augmentation
            project=str(RUNS_DIR),
            name=cfg["name"],
            exist_ok=True,
            verbose=False,
            plots=False,
        )
        train_sec = round(time.perf_counter() - t0, 1)

        best_pt = RUNS_DIR / cfg["name"] / "weights" / "best.pt"
        best_model = YOLO(str(best_pt))
        metrics = best_model.val(
            data=str(SUBSET_YAML),
            split="val",
            imgsz=cfg["imgsz"],
            batch=cfg["batch"],
            device=device,
            verbose=False,
        )

        mp = float(metrics.box.mp)
        mr = float(metrics.box.mr)
        map50 = float(metrics.box.map50)
        map50_95 = float(metrics.box.map)
        f1 = compute_f1(mp, mr)
        speed_ms = round(float(metrics.speed.get("inference", 0.0)), 2)
        params_m = round(sum(p.numel() for p in best_model.model.parameters()) / 1e6, 2)

        row = {
            "model": cfg["name"],
            "weights": cfg["weights"],
            "imgsz": cfg["imgsz"],
            "batch": cfg["batch"],
            "params_M": params_m,
            "precision": round(mp, 4),
            "recall": round(mr, 4),
            "f1": round(f1, 4),
            "mAP50": round(map50, 4),
            "mAP50_95": round(map50_95, 4),
            "inference_ms": speed_ms,
            "train_time_sec": train_sec,
        }
        results_rows.append(row)
        print(
            f"  Result {cfg['name']}: mAP50={row['mAP50']:.4f} | mAP50-95={row['mAP50_95']:.4f} | "
            f"P={row['precision']:.4f} | R={row['recall']:.4f} | F1={row['f1']:.4f} | "
            f"inf={row['inference_ms']}ms | time={train_sec}s"
        )

        # Free VRAM cleanly between runs on 4 GB GPU
        del model, best_model
        torch.cuda.empty_cache()

    csv_path = OUTPUT_DIR / "03_detector_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results_rows[0].keys()))
        writer.writeheader()
        writer.writerows(results_rows)

    # Select winner by balanced score (0.5 * mAP50 + 0.5 * mAP50-95)
    winner = max(results_rows, key=lambda r: 0.5 * r["mAP50"] + 0.5 * r["mAP50_95"])
    best_cfg = {
        "gpu_name": gpu_name,
        "selected_model": winner["model"],
        "weights": winner["weights"],
        "imgsz": winner["imgsz"],
        "batch": winner["batch"],
        "subset_metrics": winner,
        "all_results": results_rows,
    }
    best_json = OUTPUT_DIR / "03_best_config.json"
    best_json.write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")

    # Comparison chart
    names = [r["model"] for r in results_rows]
    x = range(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar([i - w for i in x], [r["mAP50"] for r in results_rows], width=w, label="mAP@50")
    ax.bar(list(x), [r["mAP50_95"] for r in results_rows], width=w, label="mAP@50-95")
    ax.bar([i + w for i in x], [r["f1"] for r in results_rows], width=w, label="F1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Detector Comparison on Balanced ROD-Dataset Subset (GPU)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    chart_path = OUTPUT_DIR / "03_detector_comparison.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(f"\nWinner: {winner['model']} (mAP@50={winner['mAP50']:.4f}, mAP@50-95={winner['mAP50_95']:.4f})")
    print(f"Saved: {csv_path}, {best_json}, {chart_path}")


if __name__ == "__main__":
    main()
