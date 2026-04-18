"""
src/evaluate.py — Comprehensive evaluation metrics and reporting.

Functions:
    quadratic_weighted_kappa()   — QWK metric (required for OA papers)
    evaluate_model()             — Run inference, collect all metrics
    print_results_table()        — Pretty-print comparison table
    run_evaluation()             — End-to-end evaluation of any saved checkpoint
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.utils import load_checkpoint


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    """
    Quadratic Weighted Kappa — the standard ordinal agreement metric for KL grading.
    Penalises predictions more when they are further from the true class.
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    n  = num_classes

    # Weight matrix: w[i,j] = (i-j)^2 / (n-1)^2
    weights = np.array([[(i - j) ** 2 / (n - 1) ** 2 for j in range(n)] for i in range(n)],
                        dtype=float)

    hist_true = np.bincount(y_true.astype(int), minlength=n).astype(float)
    hist_pred = np.bincount(y_pred.astype(int), minlength=n).astype(float)

    E = np.outer(hist_true, hist_pred)
    E = E / E.sum() if E.sum() > 0 else E

    O = cm.astype(float)
    O = O / O.sum() if O.sum() > 0 else O

    num = (weights * O).sum()
    den = (weights * E).sum()

    return 1.0 - num / den if den != 0 else 0.0


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Full metric suite for binary classification (KOP)."""
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    macro_f1  = np.mean(f1)
    kappa     = cohen_kappa_score(y_true, y_pred)
    mcc       = matthews_corrcoef(y_true, y_pred)
    cm        = confusion_matrix(y_true, y_pred, labels=[0, 1])

    # Compute specificity and sensitivity
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    sensitivity = tp / (tp + fn + 1e-8)
    specificity = tn / (tn + fp + 1e-8)
    degenerate_prediction = len(np.unique(y_pred)) == 1
    warning = ""
    if degenerate_prediction or sensitivity < 0.10 or bal_acc < 0.55:
        warning = (
            "Potential class-collapse detected in binary predictions. "
            "Check pseudo-label balance and class weighting."
        )

    return {
        "task"             : "Binary KOP",
        "accuracy"         : float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1"         : float(macro_f1),
        "kappa"            : float(kappa),
        "mcc"              : float(mcc),
        "sensitivity"      : float(sensitivity),
        "specificity"      : float(specificity),
        "degenerate_prediction": bool(degenerate_prediction),
        "warning"          : warning,
        "per_class_precision" : p.tolist(),
        "per_class_recall"    : r.tolist(),
        "per_class_f1"        : f1.tolist(),
        "class_names"      : Config.KOP_CLASS_NAMES,
        "confusion_matrix" : cm.tolist(),
    }


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> Dict:
    """Full metric suite for 5-class KOA grading."""
    acc      = accuracy_score(y_true, y_pred)
    bal_acc  = balanced_accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0
    )
    macro_f1  = float(np.mean(f1))
    qwk       = quadratic_weighted_kappa(y_true, y_pred, num_classes)
    kappa     = cohen_kappa_score(y_true, y_pred, weights="linear")
    mcc       = matthews_corrcoef(y_true, y_pred)
    cm        = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    return {
        "task"             : "Multi-class KOA (KL 0-4)",
        "accuracy"         : float(acc),
        "balanced_accuracy": float(bal_acc),
        "macro_f1"         : macro_f1,
        "qwk"              : float(qwk),
        "kappa"            : float(kappa),
        "mcc"              : float(mcc),
        "per_class_precision" : p.tolist(),
        "per_class_recall"    : r.tolist(),
        "per_class_f1"        : f1.tolist(),
        "class_names"      : Config.KOA_GRADE_NAMES,
        "confusion_matrix" : cm.tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_single_task(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    task: str = "koa",
) -> Dict:
    """
    Collect predictions for a single-task model.

    Args:
        task: 'koa' (5-class) or 'kop' (binary)

    Returns:
        dict with all metrics.
    """
    model.eval()
    all_preds, all_labels = [], []

    for images, labels, _ in tqdm(loader, desc=f"Evaluating [{task.upper()}]", leave=False):
        images = images.to(device)
        logits = model(images)
        preds  = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    if task.lower() == "kop":
        return binary_metrics(y_true, y_pred)
    return multiclass_metrics(y_true, y_pred)


@torch.no_grad()
def evaluate_multitask(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> Tuple[Dict, Dict]:
    """
    Evaluate multi-task model on dual-label dataset.

    Returns: (kop_metrics, koa_metrics)
    """
    model.eval()
    kop_preds, kop_labels = [], []
    koa_preds, koa_labels = [], []

    for batch in tqdm(loader, desc="Evaluating [MULTI-TASK]", leave=False):
        images     = batch["image"].to(device)
        kop_true   = batch["kop_label"]
        koa_true   = batch["koa_label"]

        kop_logits, koa_logits = model(images)

        kop_preds.extend(kop_logits.argmax(1).cpu().numpy())
        kop_labels.extend(kop_true.numpy())
        koa_preds.extend(koa_logits.argmax(1).cpu().numpy())
        koa_labels.extend(koa_true.numpy())

    kop_m = binary_metrics(np.array(kop_labels), np.array(kop_preds))
    koa_m = multiclass_metrics(np.array(koa_labels), np.array(koa_preds))
    return kop_m, koa_m


# ─────────────────────────────────────────────────────────────────────────────
# Pretty printing
# ─────────────────────────────────────────────────────────────────────────────

def print_metrics(metrics: Dict) -> None:
    """Print a single metric dict in a readable format."""
    print(f"\n{'─'*60}")
    print(f"  {metrics['task']}")
    print(f"{'─'*60}")
    print(f"  Accuracy        : {metrics['accuracy']*100:.2f}%")
    if "balanced_accuracy" in metrics:
        print(f"  Balanced Acc    : {metrics['balanced_accuracy']*100:.2f}%")
    print(f"  Macro F1        : {metrics['macro_f1']:.4f}")
    if "qwk" in metrics:
        print(f"  QWK             : {metrics['qwk']:.4f}")
    if "kappa" in metrics:
        print(f"  Cohen's Kappa   : {metrics['kappa']:.4f}")
    if "mcc" in metrics:
        print(f"  MCC             : {metrics['mcc']:.4f}")
    if "sensitivity" in metrics:
        print(f"  Sensitivity     : {metrics['sensitivity']:.4f}")
        print(f"  Specificity     : {metrics['specificity']:.4f}")
    if metrics.get("warning"):
        print(f"  Warning         : {metrics['warning']}")

    print(f"\n  Per-class metrics:")
    names = metrics.get("class_names", [f"Class {i}" for i in range(len(metrics["per_class_f1"]))])
    for i, name in enumerate(names):
        p  = metrics["per_class_precision"][i]
        r  = metrics["per_class_recall"][i]
        f1 = metrics["per_class_f1"][i]
        print(f"    {name:25s}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")

    print(f"\n  Confusion Matrix:")
    cm = np.array(metrics["confusion_matrix"])
    for row in cm:
        print(f"    {row.tolist()}")


def print_results_table(results: List[Dict]) -> None:
    """
    Print a comparison table across multiple experiments.

    Each dict in results should have: name, accuracy, macro_f1, qwk (optional).
    """
    print(f"\n{'═'*80}")
    print(f"  {'Model':<35} {'Acc':>7} {'Macro F1':>10} {'QWK':>8} {'Params':>10}")
    print(f"{'─'*80}")
    for r in results:
        qwk    = f"{r.get('qwk', 0.0):.4f}" if "qwk" in r else "  —   "
        params = f"{r.get('params_m', 0.0):.1f}M" if "params_m" in r else "  —  "
        print(f"  {r['name']:<35} {r['accuracy']*100:>6.2f}% {r['macro_f1']:>10.4f} {qwk:>8} {params:>10}")
    print(f"{'═'*80}\n")


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end evaluation helper
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(
    model: torch.nn.Module,
    checkpoint_path: Path,
    test_loader,
    task: str = "koa",
    save_path: Optional[Path] = None,
) -> Dict:
    """
    Load a checkpoint and evaluate on a test loader.

    Args:
        task: 'koa', 'kop', or 'multitask'
    """
    device = Config.DEVICE
    load_checkpoint(checkpoint_path, model, device=device)
    model.to(device)

    if task == "multitask":
        kop_m, koa_m = evaluate_multitask(model, test_loader, device)
        print_metrics(kop_m)
        print_metrics(koa_m)
        results = {"kop": kop_m, "koa": koa_m}
    else:
        results = evaluate_single_task(model, test_loader, device, task=task)
        print_metrics(results)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n  Results saved → {save_path}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("── evaluate.py self-test ───────────────────────────────")

    np.random.seed(42)
    y_true = np.random.randint(0, 5, 200)
    y_pred = np.clip(y_true + np.random.randint(-1, 2, 200), 0, 4)

    m = multiclass_metrics(y_true, y_pred)
    print_metrics(m)

    y_true_b = np.random.randint(0, 2, 200)
    y_pred_b = np.clip(y_true_b + np.random.randint(0, 2, 200), 0, 1)
    mb = binary_metrics(y_true_b, y_pred_b)
    print_metrics(mb)

    print("── Done ──")
