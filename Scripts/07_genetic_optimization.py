"""
07_genetic_optimization.py
--------------------------
Genetic Algorithm (evolutionary search) tuning ensemble weights, confidence
thresholds, low-light caution boost, and abstention margin STRICTLY on
the VALIDATION split (`split == "valid"`) — never touching the held-out test set.

Chromosome (7 genes):
  [w_yolo, w_vlm, w_symbolic, yolo_thresh, decision_thresh, low_light_boost, abstain_margin]

Saves:
  - output/07_ga_best_params.json
  - output/07_ga_history.csv
  - output/07_ga_convergence.png
"""

import csv
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"
SEED = 42

POP_SIZE = 60
GENERATIONS = 50
ELITE_SIZE = 6
MUTATION_RATE = 0.25
TOURNAMENT_K = 4

# Gene bounds: (low, high)
GENE_NAMES = [
    "w_yolo",
    "w_vlm",
    "w_symbolic",
    "yolo_thresh",
    "decision_thresh",
    "low_light_boost",
    "abstain_margin",
]
BOUNDS = [
    (0.10, 1.00),  # w_yolo
    (0.05, 0.80),  # w_vlm
    (0.10, 1.00),  # w_symbolic
    (0.15, 0.70),  # yolo_thresh (for standalone GA-tuned detector)
    (0.25, 0.75),  # decision_thresh (for ensemble)
    (0.00, 0.25),  # low_light_boost
    (0.02, 0.15),  # abstain_margin (uncertainty band around threshold)
]


def load_validation_data() -> dict[str, np.ndarray]:
    with (OUTPUT_DIR / "04_detector_eval_predictions.csv").open("r", encoding="utf-8") as f:
        det = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "valid"}
    with (OUTPUT_DIR / "05_vlm_predictions.csv").open("r", encoding="utf-8") as f:
        vlm = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "valid"}
    with (OUTPUT_DIR / "06_symbolic_predictions.csv").open("r", encoding="utf-8") as f:
        sym = {r["image_id"]: r for r in csv.DictReader(f) if r["split"] == "valid"}

    ids = sorted(set(det) & set(vlm) & set(sym))
    return {
        "y_true": np.array([int(det[i]["hazard_present"]) for i in ids], dtype=np.int32),
        "yolo": np.array([float(det[i]["yolo_hazard_score"]) for i in ids], dtype=np.float32),
        "vlm": np.array([float(vlm[i]["vlm_hazard_score"]) for i in ids], dtype=np.float32),
        "sym": np.array([float(sym[i]["symbolic_score"]) for i in ids], dtype=np.float32),
        "low_light": np.array([1.0 if float(sym[i]["brightness"]) < 85.0 else 0.0 for i in ids], dtype=np.float32),
    }


def evaluate_chromosome(chrom: list[float], data: dict[str, np.ndarray]) -> tuple[float, dict]:
    w_yolo, w_vlm, w_sym, _y_th, d_th, ll_boost, abs_margin = chrom
    w_sum = w_yolo + w_vlm + w_sym
    raw_score = (w_yolo * data["yolo"] + w_vlm * data["vlm"] + w_sym * data["sym"]) / w_sum
    score = np.clip(raw_score + ll_boost * data["low_light"] * (raw_score > 0.15), 0.0, 1.0)

    preds = (score >= d_th).astype(np.int32)
    abstain = np.abs(score - d_th) < abs_margin
    abstain_rate = float(np.mean(abstain))

    p = float(precision_score(data["y_true"], preds, zero_division=0))
    r = float(recall_score(data["y_true"], preds, zero_division=0))
    f1 = float(f1_score(data["y_true"], preds, zero_division=0))

    # Public-safety fitness: prioritize F1 + recall while discouraging excessive abstention
    abstain_penalty = max(0.0, abstain_rate - 0.20) * 0.50
    fitness = f1 + 0.15 * r - abstain_penalty
    return fitness, {"precision": p, "recall": r, "f1": f1, "abstain_rate": abstain_rate}


def tune_yolo_threshold(data: dict[str, np.ndarray]) -> float:
    best_th, best_score = 0.35, -1.0
    for th in np.linspace(0.15, 0.70, 56):
        preds = (data["yolo"] >= th).astype(np.int32)
        f1 = float(f1_score(data["y_true"], preds, zero_division=0))
        r = float(recall_score(data["y_true"], preds, zero_division=0))
        sc = f1 + 0.10 * r
        if sc > best_score:
            best_score = sc
            best_th = float(th)
    return round(best_th, 4)


def random_chrom(rng: random.Random) -> list[float]:
    return [rng.uniform(lo, hi) for lo, hi in BOUNDS]


def crossover(p1: list[float], p2: list[float], rng: random.Random) -> list[float]:
    return [
        p1[i] * alpha + p2[i] * (1.0 - alpha)
        for i, alpha in enumerate(rng.random() for _ in BOUNDS)
    ]


def mutate(chrom: list[float], rng: random.Random) -> list[float]:
    out = list(chrom)
    for i, (lo, hi) in enumerate(BOUNDS):
        if rng.random() < MUTATION_RATE:
            span = (hi - lo) * 0.15
            out[i] = max(lo, min(hi, out[i] + rng.gauss(0.0, span)))
    return out


def main() -> None:
    rng = random.Random(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_validation_data()
    print(f"=== Step 07: Genetic Optimization on VALID split ({len(data['y_true'])} images) ===")

    population = [random_chrom(rng) for _ in range(POP_SIZE)]
    history = []
    global_best = None
    global_best_fit = -1e9
    global_best_metrics = {}

    for gen in range(1, GENERATIONS + 1):
        scored = []
        for ind in population:
            fit, met = evaluate_chromosome(ind, data)
            scored.append((fit, ind, met))
        scored.sort(key=lambda x: x[0], reverse=True)

        best_fit, best_ind, best_met = scored[0]
        avg_fit = sum(x[0] for x in scored) / len(scored)
        if best_fit > global_best_fit:
            global_best_fit = best_fit
            global_best = list(best_ind)
            global_best_metrics = dict(best_met)

        history.append(
            {
                "generation": gen,
                "best_fitness": round(best_fit, 4),
                "avg_fitness": round(avg_fit, 4),
                "val_f1": round(best_met["f1"], 4),
                "val_recall": round(best_met["recall"], 4),
                "val_precision": round(best_met["precision"], 4),
                "val_abstain_rate": round(best_met["abstain_rate"], 4),
            }
        )

        # Next generation with elitism + tournament selection
        next_pop = [list(scored[i][1]) for i in range(ELITE_SIZE)]
        while len(next_pop) < POP_SIZE:
            c1 = max(rng.sample(scored, TOURNAMENT_K), key=lambda x: x[0])[1]
            c2 = max(rng.sample(scored, TOURNAMENT_K), key=lambda x: x[0])[1]
            child = mutate(crossover(c1, c2, rng), rng)
            next_pop.append(child)
        population = next_pop

    best_params = {name: round(global_best[i], 4) for i, name in enumerate(GENE_NAMES)}
    # Also record optimal standalone detector threshold on valid
    best_params["yolo_thresh"] = tune_yolo_threshold(data)

    # Normalized ensemble weights for clarity
    w_tot = best_params["w_yolo"] + best_params["w_vlm"] + best_params["w_symbolic"]
    normalized_weights = {
        "yolo": round(best_params["w_yolo"] / w_tot, 4),
        "vlm": round(best_params["w_vlm"] / w_tot, 4),
        "symbolic": round(best_params["w_symbolic"] / w_tot, 4),
    }

    out_json = {
        "pop_size": POP_SIZE,
        "generations": GENERATIONS,
        "fitness_formula": "F1 + 0.15 * Recall - 0.50 * max(0, abstain_rate - 0.20)",
        "best_fitness": round(global_best_fit, 4),
        "best_params": best_params,
        "normalized_weights": normalized_weights,
        "valid_metrics": {k: round(v, 4) for k, v in global_best_metrics.items()},
    }
    params_path = OUTPUT_DIR / "07_ga_best_params.json"
    params_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    hist_path = OUTPUT_DIR / "07_ga_history.csv"
    with hist_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # Convergence plot
    gens = [h["generation"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(gens, [h["best_fitness"] for h in history], label="Best Fitness", linewidth=2)
    ax.plot(gens, [h["avg_fitness"] for h in history], label="Avg Population Fitness", linestyle="--")
    ax.plot(gens, [h["val_f1"] for h in history], label="Validation F1", alpha=0.8)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Score")
    ax.set_title("Genetic Algorithm Convergence (Validation Split Only)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    chart_path = OUTPUT_DIR / "07_ga_convergence.png"
    fig.savefig(chart_path, dpi=150)
    plt.close(fig)

    print(f"Best fitness: {out_json['best_fitness']:.4f} | Val F1={global_best_metrics['f1']:.4f} Recall={global_best_metrics['recall']:.4f}")
    print(f"Normalized weights: {normalized_weights}")
    print(f"Saved: {params_path}, {hist_path}, {chart_path}")


if __name__ == "__main__":
    main()
