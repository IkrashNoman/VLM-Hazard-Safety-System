"""
10_architecture_diagram.py
--------------------------
Generates a clean, publication-ready architecture diagram for the Hybrid
Responsible Vision-Language Safety System (matching AI_CEP.pdf Section 4),
populated with the real GA-optimized weights and key evaluation metrics.

Saves:
  - output/10_architecture_diagram.png
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "output"


def draw_box(ax, x, y, w, h, title, subtitle, fc="#EEF4FB", ec="#2B5B84", title_color="#102A43", fs_title=9.5, fs_sub=7.5):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.6,
        edgecolor=ec,
        facecolor=fc,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=fs_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    ax.text(
        x + w / 2,
        y + h * 0.28,
        subtitle,
        ha="center",
        va="center",
        fontsize=fs_sub,
        color="#334E68",
        zorder=4,
    )


def arrow(ax, x1, y1, x2, y2, color="#334E68", ls="-"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        linewidth=1.5,
        linestyle=ls,
        color=color,
        zorder=2,
    )
    ax.add_patch(arr)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ga = json.loads((OUTPUT_DIR / "07_ga_best_params.json").read_text(encoding="utf-8"))
    nw = ga["normalized_weights"]
    th = ga["best_params"]["decision_thresh"]
    ll = ga["best_params"]["low_light_boost"]
    am = ga["best_params"]["abstain_margin"]

    fig, ax = plt.subplots(figsize=(14, 7.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Title banner
    ax.text(
        0.5,
        0.94,
        "Hybrid Responsible Vision-Language System for Public Safety",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#102A43",
    )
    ax.text(
        0.5,
        0.895,
        "ROD-Dataset (25 classes) | Quadro T1000 (4 GB VRAM) | Shared Held-Out Evaluation + Human-in-the-Loop Safeguards",
        ha="center",
        va="center",
        fontsize=9.2,
        color="#486581",
    )

    # Column 1: Input + Privacy Gate
    draw_box(
        ax, 0.02, 0.42, 0.14, 0.24,
        "1. Input\n& Question",
        "Public-scene image\n+ safety prompt\n+ brightness check",
        fc="#E6FFFA", ec="#0F766E", title_color="#134E4A",
    )
    draw_box(
        ax, 0.02, 0.12, 0.14, 0.18,
        "Privacy Control",
        "Optional Person-box\nGaussian blur &\nno PII retention",
        fc="#FFFBEB", ec="#B45309", title_color="#78350F", fs_title=8.8, fs_sub=7.0,
    )

    # Column 2: 3 Perception / Reasoning Branches
    draw_box(
        ax, 0.22, 0.63, 0.20, 0.19,
        "2A. Neural Detector\n(YOLOv8s, AMP)",
        f"mAP@50 = 0.897 | F1 = 0.868\n8.0 ms/img | GA weight: {nw['yolo']:.2f}",
        fc="#DBEAFE", ec="#1D4ED8", title_color="#1E3A8A",
    )
    draw_box(
        ax, 0.22, 0.39, 0.20, 0.19,
        "2B. Pretrained VLM\n(BLIP-base, FP16)",
        f"Grounded caption & hazard\nkeywords | GA weight: {nw['vlm']:.2f}",
        fc="#EDE9FE", ec="#6D28D9", title_color="#4C1D95",
    )
    draw_box(
        ax, 0.22, 0.15, 0.20, 0.19,
        "2C. Symbolic Rules\n(IF-THEN Engine)",
        f"Risk tier, proximity, clutter,\nlow-light | GA weight: {nw['symbolic']:.2f}",
        fc="#DCFCE7", ec="#15803D", title_color="#14532D",
    )

    # GA Optimization box below
    draw_box(
        ax, 0.47, 0.07, 0.21, 0.18,
        "Genetic Algorithm\n(Validation Only)",
        f"50 gens x 60 pop | F1+0.15*R\nthresh={th:.2f}, boost={ll:.2f}, margin={am:.2f}",
        fc="#FCE7F3", ec="#BE185D", title_color="#831843", fs_title=8.8, fs_sub=7.0,
    )

    # Column 3: Ensemble Fusion
    draw_box(
        ax, 0.47, 0.39, 0.20, 0.23,
        "3. Weighted\nHybrid Ensemble",
        "Normalized fusion of\nYOLO + BLIP + Symbolic\n+ low-light caution boost",
        fc="#E0F2FE", ec="#0369A1", title_color="#0C4A6E",
    )

    # Column 4: Ethical Safeguards
    draw_box(
        ax, 0.71, 0.39, 0.13, 0.23,
        "4. Ethical\nSafeguards",
        "Uncertainty band\n& low-light\nconflict check\n(no auto-action)",
        fc="#FEF3C7", ec="#D97706", title_color="#78350F", fs_title=9.0, fs_sub=7.0,
    )

    # Column 5: 3 Outcomes
    draw_box(
        ax, 0.87, 0.65, 0.11, 0.16,
        "FLAG HAZARD",
        "Human confirm\nbefore action",
        fc="#FEE2E2", ec="#DC2626", title_color="#7F1D1D", fs_title=8.0, fs_sub=6.8,
    )
    draw_box(
        ax, 0.87, 0.425, 0.11, 0.16,
        "ABSTAIN",
        "Manual review\n(low-light/unsure)",
        fc="#FFEDD5", ec="#EA580C", title_color="#7C2D12", fs_title=8.0, fs_sub=6.8,
    )
    draw_box(
        ax, 0.87, 0.20, 0.11, 0.16,
        "NO HAZARD",
        "Routine\nmonitoring",
        fc="#DCFCE7", ec="#16A34A", title_color="#14532D", fs_title=8.0, fs_sub=6.8,
    )

    # Audit log bar at bottom right
    draw_box(
        ax, 0.71, 0.07, 0.27, 0.10,
        "Traceable Audit Log & Human Queue",
        "08_decision_audit_log.csv | 12_human_review_queue.csv",
        fc="#F1F5F9", ec="#475569", title_color="#0F172A", fs_title=8.2, fs_sub=6.6,
    )

    # Arrows
    arrow(ax, 0.16, 0.56, 0.22, 0.72)
    arrow(ax, 0.16, 0.53, 0.22, 0.485)
    arrow(ax, 0.16, 0.49, 0.22, 0.245)
    arrow(ax, 0.09, 0.30, 0.09, 0.42, color="#B45309", ls="--")

    # Neuro-symbolic link (YOLO features feed Symbolic Rules)
    arrow(ax, 0.32, 0.63, 0.32, 0.34, color="#1D4ED8", ls=":")
    ax.text(0.325, 0.60, "det features", fontsize=6.5, color="#1D4ED8", va="top")

    arrow(ax, 0.42, 0.72, 0.47, 0.54)
    arrow(ax, 0.42, 0.485, 0.47, 0.505)
    arrow(ax, 0.42, 0.245, 0.47, 0.46)

    # GA -> Ensemble
    arrow(ax, 0.57, 0.25, 0.57, 0.39, color="#BE185D", ls="--")

    # Ensemble -> Safeguards -> Outcomes
    arrow(ax, 0.67, 0.505, 0.71, 0.505)
    arrow(ax, 0.84, 0.55, 0.87, 0.73, color="#DC2626")
    arrow(ax, 0.84, 0.505, 0.87, 0.505, color="#EA580C")
    arrow(ax, 0.84, 0.46, 0.87, 0.28, color="#16A34A")

    # Safeguards -> Audit Log
    arrow(ax, 0.775, 0.39, 0.775, 0.17, color="#475569", ls="--")

    # Footer caption
    ax.text(
        0.5,
        0.025,
        "Note: Dotted blue arrow shows neuro-symbolic coupling (YOLOv8s detection features feed IF-THEN rules). GA tunes parameters strictly on the validation split.",
        ha="center",
        va="center",
        fontsize=7.5,
        style="italic",
        color="#64748B",
    )

    out_path = OUTPUT_DIR / "10_architecture_diagram.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
