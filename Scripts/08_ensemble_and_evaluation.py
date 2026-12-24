"""
08_ensemble_and_evaluation.py
-----------------------------
Final shared held-out TEST evaluation comparing all 4 AI paradigms + the
Hybrid Responsible AI Ensemble with abstention & human-review escalation:
  1. Symbolic Learning (interpretable IF-THEN rules)
  2. Pretrained VLM (BLIP caption-grounded)
  3. Neural Detector (fine-tuned YOLO, default thresh=0.35)
  4. GA-Tuned Detector (YOLO + GA-optimized threshold from valid)
  5. Hybrid Ensemble (GA-weighted YOLO + BLIP + Symbolic + abstention guard)

Also produces:
  - Condition-wise fairness breakdown (clear vs. low_light vs. cluttered_occluded)
  - Traceable Responsible AI decision audit log (with escalation reason & grounded caption)
  - Failure cases summary (false negatives & false positives)
  - Comparison charts in output/
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"


def metrics_dict(y_true: list[int], y_pred: list[int], latency_ms: float, halluc_rate: float = 0.0, abstain_rate: float = 0.0) -> dict:
    return {
        "n": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "abstain_rate": round(abstain_rate, 4),
        "hallucination_rate": round(halluc_rate, 4),
        "avg_latency_ms": round(latency_ms, 2),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "02_cep_eval_manifest.csv").open("r", encoding="utf-8") as f:
        manifest = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    with (OUTPUT_DIR / "04_detector_eval_predictions.csv").open("r", encoding="utf-8") as f:
        det = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    with (OUTPUT_DIR / "05_vlm_predictions.csv").open("r", encoding="utf-8") as f:
        vlm = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    with (OUTPUT_DIR / "06_symbolic_predictions.csv").open("r", encoding="utf-8") as f:
        sym = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "test"}

    ga = json.loads((OUTPUT_DIR / "07_ga_best_params.json").read_text(encoding="utf-8"))
    p = ga["best_params"]
    w_yolo, w_vlm, w_sym = p["w_yolo"], p["w_vlm"], p["w_symbolic"]
    w_sum = w_yolo + w_vlm + w_sym
    yolo_ga_th = p["yolo_thresh"]
    d_th = p["decision_thresh"]
    ll_boost = p["low_light_boost"]
    abs_margin = p["abstain_margin"]

    ids = sorted(set(manifest) & set(det) & set(vlm) & set(sym))
    y_true = [int(manifest[i]["hazard_present"]) for i in ids]

    pred_sym = [int(sym[i]["symbolic_pred"]) for i in ids]
    pred_vlm = [int(vlm[i]["vlm_pred"]) for i in ids]
    pred_yolo_def = [1 if float(det[i]["yolo_hazard_score"]) >= 0.35 else 0 for i in ids]
    pred_yolo_ga = [1 if float(det[i]["yolo_hazard_score"]) >= yolo_ga_th else 0 for i in ids]

    pred_ens = []
    abstain_flags = []
    audit_rows = []
    failure_cases = []

    for i in ids:
        ys = float(det[i]["yolo_hazard_score"])
        vs = float(vlm[i]["vlm_hazard_score"])
        ss = float(sym[i]["symbolic_score"])
        br = float(manifest[i]["brightness"])
        cond = manifest[i]["condition"]
        gt = int(manifest[i]["hazard_present"])

        raw = (w_yolo * ys + w_vlm * vs + w_sym * ss) / w_sum
        is_ll = br < 85.0
        final_score = min(1.0, max(0.0, raw + (ll_boost if (is_ll and raw > 0.15) else 0.0)))
        ens_pred = 1 if final_score >= d_th else 0

        # Responsible AI Safeguards: abstention + human escalation
        conflict = abs(ys - vs) >= 0.55
        uncertain = abs(final_score - d_th) < abs_margin
        abstain = 1 if (uncertain or (is_ll and conflict)) else 0

        if abstain:
            decision = "ABSTAIN_HUMAN_REVIEW"
            reason = "low_confidence_boundary" if uncertain else "low_light_model_conflict"
        elif ens_pred == 1:
            decision = "FLAG_HAZARD_HUMAN_CONFIRM"
            reason = f"ensemble_score={final_score:.3f}>={d_th:.3f}"
        else:
            decision = "NO_HAZARD_DETECTED"
            reason = f"ensemble_score={final_score:.3f}<{d_th:.3f}"

        pred_ens.append(ens_pred)
        abstain_flags.append(abstain)

        audit_rows.append(
            {
                "image_id": i,
                "condition": cond,
                "brightness": br,
                "hazard_present_gt": gt,
                "primary_hazard_type": manifest[i]["primary_hazard_type"],
                "yolo_score": round(ys, 4),
                "vlm_score": round(vs, 4),
                "symbolic_score": round(ss, 4),
                "ensemble_score": round(final_score, 4),
                "ensemble_pred": ens_pred,
                "abstain_flag": abstain,
                "decision": decision,
                "reason": reason,
                "vlm_caption": vlm[i]["vlm_caption"],
                "triggered_rules": sym[i]["triggered_rules"],
                "vlm_hallucination_flag": int(vlm[i]["vlm_hallucination_flag"]),
            }
        )

        if ens_pred != gt:
            failure_cases.append(
                {
                    "image_id": i,
                    "error_type": "false_negative" if gt == 1 else "false_positive",
                    "condition": cond,
                    "primary_hazard_type": manifest[i]["primary_hazard_type"],
                    "ensemble_score": round(final_score, 4),
                    "abstained": bool(abstain),
                    "vlm_caption": vlm[i]["vlm_caption"],
                }
            )

    # Latencies and hallucination rate
    lat_yolo = sum(float(det[i]["yolo_latency_ms"]) for i in ids) / len(ids)
    lat_vlm = sum(float(vlm[i]["vlm_latency_ms"]) for i in ids) / len(ids)
    lat_sym = sum(float(sym[i]["symbolic_latency_ms"]) for i in ids) / len(ids)
    lat_ens = lat_yolo + lat_vlm + lat_sym
    vlm_halluc = sum(int(vlm[i]["vlm_hallucination_flag"]) for i in ids) / len(ids)

    # Active (non-abstained) performance of Hybrid Ensemble
    active_idx = [k for k, a in enumerate(abstain_flags) if a == 0]
    active_true = [y_true[k] for k in active_idx]
    active_pred = [pred_ens[k] for k in active_idx]
    abstain_rate = sum(abstain_flags) / len(ids)

    comparison = [
        {"system": "Symbolic Rules", **metrics_dict(y_true, pred_sym, lat_sym)},
        {"system": "Pretrained VLM (BLIP)", **metrics_dict(y_true, pred_vlm, lat_vlm, halluc_rate=vlm_halluc)},
        {"system": "Neural Detector (YOLO, t=0.35)", **metrics_dict(y_true, pred_yolo_def, lat_yolo)},
        {"system": f"GA-Tuned YOLO (t={yolo_ga_th:.2f})", **metrics_dict(y_true, pred_yolo_ga, lat_yolo)},
        {"system": "Hybrid Ensemble (all test)", **metrics_dict(y_true, pred_ens, lat_ens, halluc_rate=vlm_halluc, abstain_rate=abstain_rate)},
        {"system": "Hybrid Ensemble (non-abstained)", **metrics_dict(active_true, active_pred, lat_ens, halluc_rate=vlm_halluc, abstain_rate=abstain_rate)},
    ]

    comp_csv = OUTPUT_DIR / "08_paradigm_comparison.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison[0].keys()))
        writer.writeheader()
        writer.writerows(comparison)

    # Fairness / condition-wise breakdown
    conditions = sorted({manifest[i]["condition"] for i in ids})
    fair_rows = []
    for cond in conditions:
        idxs = [k for k, i in enumerate(ids) if manifest[i]["condition"] == cond]
        ct = [y_true[k] for k in idxs]
        cy = [pred_yolo_def[k] for k in idxs]
        cv = [pred_vlm[k] for k in idxs]
        cs = [pred_sym[k] for k in idxs]
        ce = [pred_ens[k] for k in idxs]
        ca = sum(abstain_flags[k] for k in idxs) / max(len(idxs), 1)
        fair_rows.append(
            {
                "condition": cond,
                "count": len(idxs),
                "yolo_f1": round(float(f1_score(ct, cy, zero_division=0)), 4),
                "vlm_f1": round(float(f1_score(ct, cv, zero_division=0)), 4),
                "symbolic_f1": round(float(f1_score(ct, cs, zero_division=0)), 4),
                "ensemble_f1": round(float(f1_score(ct, ce, zero_division=0)), 4),
                "ensemble_recall": round(float(recall_score(ct, ce, zero_division=0)), 4),
                "ensemble_abstain_rate": round(ca, 4),
            }
        )

    fair_csv = OUTPUT_DIR / "08_fairness_by_condition.csv"
    with fair_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fair_rows)

    audit_csv = OUTPUT_DIR / "08_decision_audit_log.csv"
    with audit_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

    final_json = {
        "test_set_size": len(ids),
        "ga_normalized_weights": ga["normalized_weights"],
        "ga_best_params": p,
        "comparison": comparison,
        "fairness_by_condition": fair_rows,
        "failure_count": len(failure_cases),
        "failure_cases_sample": failure_cases[:25],
    }
    final_path = OUTPUT_DIR / "08_final_evaluation.json"
    final_path.write_text(json.dumps(final_json, indent=2), encoding="utf-8")

    # Chart 1: Paradigm comparison
    plot_items = comparison[:5]
    labels = [c["system"].replace(" (all test)", "") for c in plot_items]
    x = range(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([k - w for k in x], [c["precision"] for c in plot_items], width=w, label="Precision")
    ax.bar(list(x), [c["recall"] for c in plot_items], width=w, label="Recall")
    ax.bar([k + w for k in x], [c["f1"] for c in plot_items], width=w, label="F1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Comparison of AI Paradigms on Shared Held-Out Test Set")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "08_paradigm_comparison.png", dpi=150)
    plt.close(fig)

    # Chart 2: Fairness by condition
    clabels = [r["condition"] for r in fair_rows]
    cx = range(len(clabels))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar([k - 0.27 for k in cx], [r["yolo_f1"] for r in fair_rows], width=0.18, label="YOLO F1")
    ax.bar([k - 0.09 for k in cx], [r["vlm_f1"] for r in fair_rows], width=0.18, label="BLIP VLM F1")
    ax.bar([k + 0.09 for k in cx], [r["symbolic_f1"] for r in fair_rows], width=0.18, label="Symbolic F1")
    ax.bar([k + 0.27 for k in cx], [r["ensemble_f1"] for r in fair_rows], width=0.18, label="Hybrid Ensemble F1")
    ax.set_xticks(list(cx))
    ax.set_xticklabels(clabels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 Score")
    ax.set_title("Fairness / Robustness Check Across Visual Conditions (Test Set)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "08_fairness_by_condition.png", dpi=150)
    plt.close(fig)

    print("=== Step 08: Final Shared Held-Out Test Evaluation ===")
    for row in comparison:
        print(
            f"  {row['system']:32s} | P={row['precision']:.4f} R={row['recall']:.4f} "
            f"F1={row['f1']:.4f} Acc={row['accuracy']:.4f} Abstain={row['abstain_rate']:.2%} "
            f"Halluc={row['hallucination_rate']:.2%} Lat={row['avg_latency_ms']}ms"
        )
    print(f"Saved: {comp_csv}, {fair_csv}, {audit_csv}, {final_path}")


if __name__ == "__main__":
    main()
