"""
src/utils.py — Shared helper functions.

Covers: reproducibility, checkpointing, early stopping,
        image deduplication, file discovery, and plotting utilities.
"""
import hashlib
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

# ---------------------------------------------------------------------------—
# ── Reproducibility ───────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

def set_all_seeds(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    # Deterministic convolutions (slight speed cost)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------—
# ── Checkpointing ─────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

def save_checkpoint(
    state: dict,
    checkpoint_dir: Path,
    filename: str,
) -> None:
    """Save a PyTorch checkpoint dict to disk."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / filename
    torch.save(state, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """
    Load a checkpoint and restore model (+ optionally optimizer/scheduler) state.
    Returns the full checkpoint dict so callers can read epoch, history, etc.
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint


def save_experiment_config(config_dict: dict, results: dict, save_path: Path) -> None:
    """Save full experiment config + results to a JSON log for reproducibility."""
    log = {
        "timestamp": datetime.now().isoformat(),
        "torch_version": torch.__version__,
        "python_version": sys.version,
        "config": config_dict,
        "results": results,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(log, f, indent=2, default=str)
    print(f"  Experiment log saved → {save_path}")


# ---------------------------------------------------------------------------—
# ── Early Stopping ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

class EarlyStopping:
    """
    Stop training when a monitored metric has stopped improving.

    Args:
        patience : Number of epochs to wait after last improvement.
        mode     : 'max' (higher is better) or 'min' (lower is better).
        delta    : Minimum change to qualify as improvement.
    """

    def __init__(self, patience: int = 7, mode: str = "max", delta: float = 1e-4):
        self.patience    = patience
        self.mode        = mode
        self.delta       = delta
        self.best        = None
        self.counter     = 0
        self.should_stop = False

    def __call__(self, metric: float) -> bool:
        if self.best is None:
            self.best = metric
            return False

        improved = (
            metric > self.best + self.delta
            if self.mode == "max"
            else metric < self.best - self.delta
        )

        if improved:
            self.best    = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


# ---------------------------------------------------------------------------—
# ── Class-weight computation ──────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

def compute_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
    """
    Compute inverse-frequency class weights (useful for imbalanced datasets).
    Returns a 1-D tensor of shape [num_classes].
    """
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.where(counts == 0, 1.0, counts)          # avoid div-by-zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes       # normalise
    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(labels: List[int], num_classes: int) -> WeightedRandomSampler:
    """Create a WeightedRandomSampler for balanced mini-batches."""
    class_weights = compute_class_weights(labels, num_classes)
    sample_weights = [class_weights[lbl].item() for lbl in labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# ---------------------------------------------------------------------------—
# ── Image deduplication ───────────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

def image_md5(path: Path, chunk: int = 8192) -> str:
    """Return MD5 hex digest of an image file (for deduplication)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def deduplicate_images(image_paths: List[Path]) -> Tuple[List[Path], List[Path]]:
    """
    Remove exact duplicates from a list of image paths based on MD5 hash.

    Returns:
        unique    : List of unique image paths (first occurrence kept).
        duplicate : List of duplicate paths removed.
    """
    seen: Dict[str, Path] = {}
    unique, duplicate = [], []
    for p in image_paths:
        digest = image_md5(p)
        if digest not in seen:
            seen[digest] = p
            unique.append(p)
        else:
            duplicate.append(p)
    return unique, duplicate


# ---------------------------------------------------------------------------—
# ── Dataset discovery ─────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_image_paths(root: Path, recursive: bool = True) -> List[Path]:
    """Return all image files under root directory."""
    paths = []
    pattern = "**/*" if recursive else "*"
    for ext in IMG_EXTENSIONS:
        paths.extend(root.glob(f"{pattern}{ext}"))
        paths.extend(root.glob(f"{pattern}{ext.upper()}"))
    return sorted(set(paths))


def count_images_per_class(class_dirs: Dict[str, Path]) -> Dict[str, int]:
    """Return {class_name: image_count} for a dict of class directories."""
    return {cls: len(get_image_paths(d)) for cls, d in class_dirs.items()}


def verify_dataset(root: Path, expected_classes: List[str]) -> bool:
    """Check that expected class subfolders exist and contain images."""
    ok = True
    for cls in expected_classes:
        d = root / cls
        if not d.is_dir():
            print(f"  ✗ Missing folder: {d}")
            ok = False
        else:
            n = len(get_image_paths(d))
            if n == 0:
                print(f"  ✗ Empty folder: {d}")
                ok = False
            else:
                print(f"  ✓ {cls}: {n} images")
    return ok


# ---------------------------------------------------------------------------—
# ── Plotting ──────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

def plot_training_history(
    history: dict,
    save_path: Optional[Path] = None,
    title: str = "Training History",
) -> None:
    """
    Plot train/val loss and accuracy curves from a history dict.

    Supports single-task (keys: train_loss, val_loss, train_acc, val_acc)
    and multi-task histories.
    """
    single_task_keys = ["train_loss", "val_loss", "train_acc", "val_acc"]
    multi_task_keys  = [
        "train_total_loss", "val_total_loss",
        "train_koa_acc", "val_koa_acc",
        "train_kop_acc", "val_kop_acc",
        "val_koa_qwk",
    ]

    is_multi = any(k in history for k in multi_task_keys)

    fig, axes = plt.subplots(1, 2 if not is_multi else 3, figsize=(14, 4))
    fig.suptitle(title, fontsize=14, fontweight="bold")
    epochs = range(1, len(next(iter(history.values()))) + 1)

    if not is_multi:
        # ── Loss ──
        ax = axes[0]
        ax.plot(epochs, history["train_loss"], label="Train", color="#2980b9")
        ax.plot(epochs, history["val_loss"], label="Val", color="#e74c3c", linestyle="--")
        ax.set_title("Loss"); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)

        # ── Accuracy ──
        ax = axes[1]
        ax.plot(epochs, history["train_acc"], label="Train", color="#2980b9")
        ax.plot(epochs, history["val_acc"], label="Val", color="#e74c3c", linestyle="--")
        ax.set_title("Accuracy (%)"); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)

    else:
        # ── Total loss ──
        ax = axes[0]
        ax.plot(epochs, history["train_total_loss"], label="Train", color="#2980b9")
        ax.plot(epochs, history["val_total_loss"], label="Val", color="#e74c3c", linestyle="--")
        ax.set_title("Total Loss"); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)

        # ── KOA Accuracy ──
        ax = axes[1]
        ax.plot(epochs, history["train_koa_acc"], label="Train KOA", color="#27ae60")
        ax.plot(epochs, history["val_koa_acc"], label="Val KOA", color="#27ae60", linestyle="--")
        ax.plot(epochs, history["train_kop_acc"], label="Train KOP", color="#8e44ad")
        ax.plot(epochs, history["val_kop_acc"], label="Val KOP", color="#8e44ad", linestyle="--")
        ax.set_title("Accuracy (%)"); ax.set_xlabel("Epoch"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

        # ── QWK ──
        ax = axes[2]
        if "val_koa_qwk" in history:
            ax.plot(epochs, history["val_koa_qwk"], label="Val KOA QWK", color="#e67e22")
        ax.set_title("Quadratic Weighted Kappa"); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved → {save_path}")
    plt.show()


def plot_class_distribution(
    counts: Dict[str, int],
    title: str = "Class Distribution",
    save_path: Optional[Path] = None,
) -> None:
    """Bar chart of class image counts."""
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(list(counts.keys()), list(counts.values()), color="#3498db", edgecolor="white")
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("# Images")
    for bar, v in zip(bars, counts.values()):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 5, str(v), ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------—
# ── Self-test ─────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------—

if __name__ == "__main__":
    print("── utils.py self-test ──────────────────────────────────")
    set_all_seeds(42)
    print("✓ Seeds set")

    es = EarlyStopping(patience=3, mode="max")
    for v in [0.80, 0.82, 0.81, 0.81, 0.81]:
        stop = es(v)
        print(f"  metric={v:.2f}  best={es.best:.2f}  counter={es.counter}  stop={stop}")

    w = compute_class_weights([0, 0, 0, 1, 1, 2], num_classes=3)
    print(f"✓ Class weights: {w.tolist()}")

    try:
        import torch
        device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        print(f"✓ Device: {device}")
    except Exception as e:
        print(f"✗ Device check failed: {e}")

    print("── Done ──")
