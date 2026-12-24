"""
12_safety_escalation_and_hardware.py
------------------------------------
Generates operational CLO-4 / T4 artifacts directly from existing outputs:
  1. output/12_human_review_queue.csv
       Prioritized escalation queue for every test image where the system
       abstained (`ABSTAIN_HUMAN_REVIEW`) or flagged a hazard
       (`FLAG_HAZARD_HUMAN_CONFIRM`), with SLA priority, assigned human role,
       and verification checklist.
  2. output/12_failure_cases_sheet.csv
       Complete list of test-set errors (false positives / false negatives)
       with full scores, BLIP caption, rules fired, and likely cause label.
  3. output/12_system_disclosure.json
       Exact hardware, Python/library versions, model IDs, best.pt SHA256
       checksum, dataset provenance, and known limitations.
"""

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "08_decision_audit_log.csv").open("r", encoding="utf-8") as f:
        audit_rows = list(csv.DictReader(f))

    # --- 1. Human-review escalation queue ---
    queue_rows = []
    for r in audit_rows:
        decision = r["decision"]
        if decision == "NO_HAZARD_DETECTED":
            continue
        is_ll = r["condition"] == "low_light"
        if decision == "ABSTAIN_HUMAN_REVIEW":
            priority = "P1_URGENT"
            role = "Safety Officer (manual inspection)"
            sla = "15 min"
            action = "Do not rely on automated score; inspect raw image & lighting before clearing area."
        elif is_ll:
            priority = "P1_HIGH"
            role = "Safety Officer"
            sla = "30 min"
            action = "Confirm potential hazard detected under low-light conditions."
        else:
            priority = "P2_STANDARD"
            role = "Facilities Supervisor"
            sla = "2 hours"
            action = "Verify flagged obstacle and schedule remediation if blocking walkway."

        queue_rows.append(
            {
                "priority": priority,
                "sla_target": sla,
                "assigned_role": role,
                "image_id": r["image_id"],
                "decision": decision,
                "condition": r["condition"],
                "ensemble_score": r["ensemble_score"],
                "primary_hazard_type": r["primary_hazard_type"],
                "triggered_rules": r["triggered_rules"],
                "vlm_caption": r["vlm_caption"],
                "required_action": action,
            }
        )

    queue_rows.sort(key=lambda x: (x["priority"], -float(x["ensemble_score"])))
    queue_csv = OUTPUT_DIR / "12_human_review_queue.csv"
    with queue_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(queue_rows[0].keys()))
        writer.writeheader()
        writer.writerows(queue_rows)

    # --- 2. Failure cases error analysis sheet ---
    failure_rows = []
    for r in audit_rows:
        gt = int(r["hazard_present_gt"])
        pred = int(r["ensemble_pred"])
        if gt == pred:
            continue
        err_type = "false_negative" if gt == 1 else "false_positive"
        if r["condition"] == "low_light":
            cause = "low_light_degradation"
        elif int(r["vlm_hallucination_flag"]) == 1:
            cause = "vlm_unsupported_object_or_signal_noise"
        else:
            cause = "borderline_confidence_or_occlusion"

        failure_rows.append(
            {
                "image_id": r["image_id"],
                "error_type": err_type,
                "likely_cause": cause,
                "condition": r["condition"],
                "brightness": r["brightness"],
                "primary_hazard_type": r["primary_hazard_type"],
                "yolo_score": r["yolo_score"],
                "vlm_score": r["vlm_score"],
                "symbolic_score": r["symbolic_score"],
                "ensemble_score": r["ensemble_score"],
                "abstained": r["abstain_flag"],
                "vlm_caption": r["vlm_caption"],
                "triggered_rules": r["triggered_rules"],
            }
        )

    fail_csv = OUTPUT_DIR / "12_failure_cases_sheet.csv"
    if failure_rows:
        with fail_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(failure_rows[0].keys()))
            writer.writeheader()
            writer.writerows(failure_rows)

    # --- 3. Reproducibility & Hardware Disclosure ---
    best_pt = OUTPUT_DIR / "04_best_model" / "best.pt"
    disclosure = {
        "hardware": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
            "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
            "cuda_version": torch.version.cuda,
        },
        "packages": {
            p: pkg_version(p)
            for p in ("torch", "torchvision", "ultralytics", "transformers", "pillow", "numpy", "scikit-learn", "matplotlib")
        },
        "models": {
            "detector_winner": "yolov8s (pretrained YOLOv8s fine-tuned on ROD-Dataset prepared/large, 15 epochs, imgsz=416, AMP)",
            "detector_weights_path": "output/04_best_model/best.pt",
            "detector_weights_sha256": sha256_file(best_pt) if best_pt.exists() else "missing",
            "detector_weights_size_mb": round(best_pt.stat().st_size / (1024 ** 2), 2) if best_pt.exists() else 0.0,
            "vlm_model_id": "Salesforce/blip-image-captioning-base (FP16 zero-shot)",
        },
        "dataset_provenance": {
            "name": "ROD-Dataset (Obstacle Detection Dataset)",
            "source": "https://www.kaggle.com/datasets/abtinzandi/obstacle-detection-dataset",
            "total_original_images": 24326,
            "polygons_converted_to_bbox": 5138,
            "cep_eval_manifest": "400 balanced images (200 valid, 200 test)",
        },
        "known_limitations": [
            "Neuro-symbolic coupling: symbolic rules consume fine-tuned YOLOv8s outputs rather than raw pixels.",
            "BLIP proxy hallucination rate (48%) is inflated because ROD-Dataset only annotates 25 classes.",
            "Low-light test subgroup is modest (n=20) and shows the largest F1 drop (0.8235 vs 1.0000 clear; BLIP 0.0000).",
            "Binary hazard evaluation depends on the documented risk-tier ontology; 25-class object detection mAP is reported separately (mAP@50=0.8969).",
            "System is strictly decision-support with human-in-the-loop review and never triggers autonomous punitive or safety-critical actions.",
        ],
    }
    disc_path = OUTPUT_DIR / "12_system_disclosure.json"
    disc_path.write_text(json.dumps(disclosure, indent=2), encoding="utf-8")

    print("=== Step 12: Safety Escalation Queue, Failure Cases & Disclosure ===")
    print(f"Escalation queue : {len(queue_rows)} items -> {queue_csv}")
    print(f"Failure cases    : {len(failure_rows)} items -> {fail_csv}")
    print(f"System disclosure: {disc_path}")


if __name__ == "__main__":
    main()
