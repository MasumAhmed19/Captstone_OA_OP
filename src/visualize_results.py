"""
src/visualize_results.py — Create all paper-ready figures.

Generates publication-quality figures from saved experiment results:
    1. Confusion matrices (KOA and KOP)
    2. Per-class bar charts (Precision / Recall / F1)
    3. Training curves
    4. Ablation comparison bar chart
    5. Baseline comparison bar chart
    6. Clinical Attention Score distribution

Usage:
    python src/visualize_results.py
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config

matplotlib.rcParams.update({
    "font.family"      : "sans-serif",
    "axes.spines.top"  : False,
    "axes.spines.right": False,
    "axes.grid"        : True,
    "grid.alpha"       : 0.3,
})

RESULTS_DIR = Config.RESULTS_DIR
FIGS_DIR    = Config.FIGURES_DIR
FIGS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Confusion matrix
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    cm: List[List[int]],
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[Path] = None,
    normalise: bool = True,
) -> None:
    cm_arr = np.array(cm, dtype=float)
    if normalise:
        cm_arr = cm_arr / (cm_arr.sum(axis=1, keepdims=True) + 1e-8)
        fmt    = ".2f"
    else:
        cm_arr = cm_arr.astype(int)
        fmt    = "d"

    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.4),
                                    max(5, len(class_names) * 1.2)))
    sns.heatmap(
        cm_arr, annot=True, fmt=fmt, cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8},
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path.name}")
    plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Per-class bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_per_class_metrics(
    metrics: Dict,
    title: str = "Per-class Metrics",
    save_path: Optional[Path] = None,
) -> None:
    names = metrics.get("class_names", [f"C{i}" for i in range(len(metrics["per_class_f1"]))])
    p_arr = np.array(metrics["per_class_precision"])
    r_arr = np.array(metrics["per_class_recall"])
    f_arr = np.array(metrics["per_class_f1"])

    x     = np.arange(len(names))
    width = 0.26

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.8), 5))
    bars1 = ax.bar(x - width, p_arr, width, label="Precision", color="#3498db", edgecolor="white")
    bars2 = ax.bar(x,         r_arr, width, label="Recall",    color="#2ecc71", edgecolor="white")
    bars3 = ax.bar(x + width, f_arr, width, label="F1-Score",  color="#e74c3c", edgecolor="white")

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path.name}")
    plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Baseline comparison bar chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_baseline_comparison(
    results: List[Dict],
    metric: str = "accuracy",
    title: str = "Model Comparison",
    save_path: Optional[Path] = None,
) -> None:
    names  = [r["name"] for r in results]
    values = [r.get(metric, r.get("accuracy", 0)) for r in results]
    if metric == "accuracy":
        values = [v * 100 for v in values]

    colors = ["#95a5a6"] * (len(names) - 1) + ["#e74c3c"]   # highlight last = ours

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.8), 5))
    bars    = ax.bar(names, values, color=colors, edgecolor="white", width=0.6)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3,
                f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ylabel = "Accuracy (%)" if metric == "accuracy" else metric.upper()
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path.name}")
    plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Training curves
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves_from_json(
    history_path: Path,
    title: str = "Training Curves",
    save_path: Optional[Path] = None,
) -> None:
    with open(history_path) as f:
        history = json.load(f)

    is_multi = "train_koa_acc" in history
    epochs   = range(1, len(next(iter(history.values()))) + 1)

    if is_multi:
        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.suptitle(title, fontsize=13, fontweight="bold")

        axes[0].plot(epochs, history.get("train_total_loss", []), label="Train", color="#2980b9")
        axes[0].plot(epochs, history.get("val_total_loss",   []), label="Val",   color="#e74c3c", ls="--")
        axes[0].set_title("Total Loss"); axes[0].legend()

        axes[1].plot(epochs, history.get("train_koa_acc", []), label="Train KOA", color="#27ae60")
        axes[1].plot(epochs, history.get("val_koa_acc",   []), label="Val KOA",   color="#27ae60", ls="--")
        axes[1].plot(epochs, history.get("train_kop_acc", []), label="Train KOP", color="#8e44ad")
        axes[1].plot(epochs, history.get("val_kop_acc",   []), label="Val KOP",   color="#8e44ad", ls="--")
        axes[1].set_title("Accuracy (%)"); axes[1].legend(fontsize=7)

        axes[2].plot(epochs, history.get("val_koa_qwk", []), label="Val KOA QWK", color="#e67e22")
        axes[2].set_title("Quadratic Weighted Kappa"); axes[2].legend()

        for ax in axes:
            ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        fig.suptitle(title, fontsize=13, fontweight="bold")

        axes[0].plot(epochs, history.get("train_loss", []), label="Train", color="#2980b9")
        axes[0].plot(epochs, history.get("val_loss",   []), label="Val",   color="#e74c3c", ls="--")
        axes[0].set_title("Loss"); axes[0].legend()

        axes[1].plot(epochs, history.get("train_acc", []), label="Train", color="#2980b9")
        axes[1].plot(epochs, history.get("val_acc",   []), label="Val",   color="#e74c3c", ls="--")
        axes[1].set_title("Accuracy (%)"); axes[1].legend()

        for ax in axes:
            ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path.name}")
    plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main — generate all figures from saved result files
# ─────────────────────────────────────────────────────────────────────────────

def generate_all_figures():
    print("\n" + "=" * 60)
    print("  Generating Paper Figures")
    print("=" * 60)

    # ── 1. Teacher training curves ────────────────────────────────────────────
    teacher_hist = Config.CHECKPOINT_DIR / "teacher" / "history.json"
    if teacher_hist.exists():
        print("\n  [1] Teacher training curves")
        plot_training_curves_from_json(
            teacher_hist,
            title="Binary KOP Teacher — Training History",
            save_path=FIGS_DIR / "teacher_training.png",
        )

    # ── 2. Multi-task training curves ─────────────────────────────────────────
    mt_hist = Config.CHECKPOINT_DIR / "multitask" / "history.json"
    if mt_hist.exists():
        print("\n  [2] Multi-task training curves")
        plot_training_curves_from_json(
            mt_hist,
            title="Multi-Task Model — Training History",
            save_path=FIGS_DIR / "multitask_training.png",
        )

    # ── 3. Baseline comparison ─────────────────────────────────────────────────
    baseline_results = RESULTS_DIR / "phase2_baselines" / "all_baseline_results.json"
    if baseline_results.exists():
        print("\n  [3] Baseline comparison")
        with open(baseline_results) as f:
            results = json.load(f)
        plot_baseline_comparison(
            results, metric="accuracy",
            title="Baseline Comparison — KOA Accuracy",
            save_path=FIGS_DIR / "baseline_comparison_acc.png",
        )
        plot_baseline_comparison(
            results, metric="qwk",
            title="Baseline Comparison — Quadratic Weighted Kappa",
            save_path=FIGS_DIR / "baseline_comparison_qwk.png",
        )

    # ── 4. Ablation comparison ─────────────────────────────────────────────────
    ablation_results = RESULTS_DIR / "phase3_multitask" / "ablation_results.json"
    if ablation_results.exists():
        print("\n  [4] Ablation comparison")
        with open(ablation_results) as f:
            abl = json.load(f)
        plot_baseline_comparison(
            abl, metric="qwk",
            title="Ablation Study — KOA QWK",
            save_path=FIGS_DIR / "ablation_qwk.png",
        )

    # ── 5. Multi-task test confusion matrices ─────────────────────────────────
    mt_log = RESULTS_DIR / "phase3_multitask" / "experiment_log.json"
    if mt_log.exists():
        print("\n  [5] Confusion matrices")
        with open(mt_log) as f:
            log = json.load(f)
        results = log.get("results", {})

        if "koa" in results and "confusion_matrix" in results["koa"]:
            plot_confusion_matrix(
                results["koa"]["confusion_matrix"],
                Config.KOA_GRADE_NAMES,
                title="Multi-Task Model — KOA Confusion Matrix (Test)",
                save_path=FIGS_DIR / "cm_koa.png",
            )
        if "kop" in results and "confusion_matrix" in results["kop"]:
            plot_confusion_matrix(
                results["kop"]["confusion_matrix"],
                Config.KOP_CLASS_NAMES,
                title="Multi-Task Model — KOP Confusion Matrix (Test)",
                normalise=False,
                save_path=FIGS_DIR / "cm_kop.png",
            )
        if "koa" in results:
            plot_per_class_metrics(
                results["koa"],
                title="Multi-Task Model — Per-class KOA (Test)",
                save_path=FIGS_DIR / "per_class_koa.png",
            )

    # ── 6. Clinical Attention Score distribution ───────────────────────────────
    cas_path = RESULTS_DIR / "phase4_xai" / "cas_results.json"
    if cas_path.exists():
        print("\n  [6] Clinical Attention Score distribution")
        with open(cas_path) as f:
            cas = json.load(f)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle("Clinical Attention Score Distribution", fontweight="bold")
        for ax, key, label, color in [
            (axes[0], "kop_cas_scores", "KOP (Osteoporosis)", "#8e44ad"),
            (axes[1], "koa_cas_scores", "KOA (Arthritis)",    "#27ae60"),
        ]:
            scores = cas.get(key, [])
            if scores:
                ax.hist(scores, bins=15, color=color, edgecolor="white", alpha=0.85)
                ax.axvline(np.mean(scores), color="red", ls="--",
                           label=f"Mean={np.mean(scores):.3f}")
                ax.set_title(label); ax.set_xlabel("CAS (IoU)"); ax.legend()
        plt.tight_layout()
        plt.savefig(FIGS_DIR / "cas_distribution.png", dpi=200, bbox_inches="tight")
        print(f"  Saved: cas_distribution.png")
        plt.show()

    print(f"\n  ✓ All figures saved to: {FIGS_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    generate_all_figures()
