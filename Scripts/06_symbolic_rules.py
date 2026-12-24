"""
06_symbolic_rules.py
--------------------
Interpretable Symbolic Learning / Rule-Based Hazard Engine.
Uses explicit, human-auditable IF-THEN rules over structured scene features
extracted from the detector output + image luminance (brightness):
  R1: High-risk obstacle detected with confidence >= 0.35 -> +0.70 risk
  R2: Prominent medium-risk object (area >= 0.08, conf >= 0.35) -> +0.55 risk
  R3: Cluttered walkway (>= 4 detected objects) -> +0.20 risk
  R4: Low-light scene (brightness < 85) with any obstacle signal -> +0.15 risk
  R5: Safe/clear scene (no high-risk and no prominent medium-risk) -> 0.00 risk

Saves:
  - output/06_symbolic_predictions.csv
  - output/06_symbolic_summary.json
"""

import csv
import json
from pathlib import Path
import time

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"

RULES = [
    ("R1_high_risk_obstacle", "IF high_risk_conf >= 0.35 THEN add +0.70 risk"),
    ("R2_prominent_medium_object", "IF med_prom_conf >= 0.35 AND max_area >= 0.08 THEN add +0.55 risk"),
    ("R3_cluttered_scene", "IF num_detections >= 4 THEN add +0.20 risk"),
    ("R4_low_light_caution", "IF brightness < 85 AND (high_risk_conf >= 0.20 OR med_prom_conf >= 0.20) THEN add +0.15 risk"),
]


def evaluate_rules(det_row: dict, brightness: float) -> tuple[float, int, list[str]]:
    high_conf = float(det_row["yolo_high_risk_conf"])
    med_conf = float(det_row["yolo_med_prom_conf"])
    max_area = float(det_row["yolo_max_area"])
    num_det = int(det_row["yolo_num_detections"])

    score = 0.0
    triggered = []

    if high_conf >= 0.35:
        score += 0.70
        triggered.append("R1_high_risk_obstacle")
    if med_conf >= 0.35 and max_area >= 0.08:
        score += 0.55
        triggered.append("R2_prominent_medium_object")
    if num_det >= 4:
        score += 0.20
        triggered.append("R3_cluttered_scene")
    if brightness < 85.0 and (high_conf >= 0.20 or med_conf >= 0.20):
        score += 0.15
        triggered.append("R4_low_light_caution")

    if not triggered:
        triggered.append("R5_no_hazard_rule_fired")

    score = round(min(1.0, score), 4)
    pred = 1 if score >= 0.50 else 0
    return score, pred, triggered


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT_DIR / "02_cep_eval_manifest.csv"
    det_path = OUTPUT_DIR / "04_detector_eval_predictions.csv"

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = {r["image_id"]: r for r in csv.DictReader(f)}
    with det_path.open("r", encoding="utf-8") as f:
        det_rows = list(csv.DictReader(f))

    out_rows = []
    rule_hits = {name: 0 for name, _ in RULES}
    rule_tp = {name: 0 for name, _ in RULES}

    for det in det_rows:
        img_id = det["image_id"]
        m = manifest[img_id]
        brightness = float(m["brightness"])
        y_true = int(det["hazard_present"])

        t0 = time.perf_counter()
        sym_score, sym_pred, triggered = evaluate_rules(det, brightness)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        for rname in triggered:
            if rname in rule_hits:
                rule_hits[rname] += 1
                if y_true == 1:
                    rule_tp[rname] += 1

        out_rows.append(
            {
                "image_id": img_id,
                "split": det["split"],
                "condition": det["condition"],
                "hazard_present": y_true,
                "brightness": brightness,
                "symbolic_score": sym_score,
                "symbolic_pred": sym_pred,
                "triggered_rules": "|".join(triggered),
                "symbolic_latency_ms": lat_ms,
            }
        )

    csv_path = OUTPUT_DIR / "06_symbolic_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    summary = {
        "rules": [{"name": n, "definition": d, "hits": rule_hits[n], "precision": round(rule_tp[n] / max(rule_hits[n], 1), 4)} for n, d in RULES],
    }
    for split in ("valid", "test"):
        sub = [r for r in out_rows if r["split"] == split]
        y_true = [r["hazard_present"] for r in sub]
        y_pred = [r["symbolic_pred"] for r in sub]
        summary[split] = {
            "count": len(sub),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "avg_latency_ms": round(sum(r["symbolic_latency_ms"] for r in sub) / max(len(sub), 1), 4),
        }

    sum_path = OUTPUT_DIR / "06_symbolic_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== Step 06: Symbolic Rule Engine ===")
    print(f"Valid: P={summary['valid']['precision']:.4f} R={summary['valid']['recall']:.4f} F1={summary['valid']['f1']:.4f}")
    print(f"Test : P={summary['test']['precision']:.4f} R={summary['test']['recall']:.4f} F1={summary['test']['f1']:.4f}")
    print(f"Saved: {csv_path}, {sum_path}")


if __name__ == "__main__":
    main()
