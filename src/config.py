"""
src/config.py — Centralized configuration (single source of truth).

All hyperparameters, paths, and constants live here.
Never hardcode values in training scripts — always import from here.
"""
import torch
from pathlib import Path

# ── Project root (this file is at <root>/src/config.py) ──────────────────────
_SRC_DIR     = Path(__file__).parent.resolve()
PROJECT_ROOT = _SRC_DIR.parent


class Config:
    """
    Static configuration class.
    Import and use as: from src.config import Config
    """

    # ─────────────────────────────────────────────────────────────────────────
    # Paths
    # ─────────────────────────────────────────────────────────────────────────
    PROJECT_ROOT   = PROJECT_ROOT
    DATA_ROOT      = PROJECT_ROOT / "data"
    RAW_DATA       = DATA_ROOT / "raw"
    PROCESSED_DATA = DATA_ROOT / "processed"
    DUAL_LABEL_DIR = DATA_ROOT / "dual_label"

    KOA_RAW = RAW_DATA / "KOA_kaggle"
    KOP_RAW = RAW_DATA / "KOP_binary"

    CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
    FINAL_DIR      = PROJECT_ROOT / "models" / "final"
    RESULTS_DIR    = PROJECT_ROOT / "results"
    LOG_DIR        = PROJECT_ROOT / "logs"
    FIGURES_DIR    = RESULTS_DIR / "figures"

    PSEUDO_LABELS_PATH = PROCESSED_DATA / "pseudo_labels_binary_kop.json"

    # ─────────────────────────────────────────────────────────────────────────
    # Device — auto-detect MPS (Apple Silicon) → CUDA → CPU
    # ─────────────────────────────────────────────────────────────────────────
    @staticmethod
    def get_device() -> torch.device:
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    # Evaluated once at import time
    DEVICE: torch.device = None  # set below class definition

    # ─────────────────────────────────────────────────────────────────────────
    # Data
    # ─────────────────────────────────────────────────────────────────────────
    IMG_SIZE    = 224   # Resize target; increase to 380 only if memory allows
    BATCH_SIZE  = 16    # Safe for Mac M4 16GB. Reduce to 8 if you get OOM
    NUM_WORKERS = 0     # Set to 0 on Mac to avoid multiprocessing pickle/fork errors

    # KOA — Kellgren-Lawrence grades 0-4
    KOA_CLASSES = 5
    # Upweight rare/ambiguous grades:  grade4 (very rare), grade1 (hard)
    KOA_CLASS_WEIGHTS = [0.5, 2.0, 1.5, 2.0, 4.0]

    # KOP — Binary: Normal=0, Osteoporosis=1
    KOP_CLASSES       = 2
    KOP_CLASS_WEIGHTS = [1.0, 1.5]   # Slightly favour osteoporosis recall

    # KOA folder → label index mapping (supports numeric AND string folder names)
    KOA_FOLDER_MAP = {
        "0": 0, "1": 1, "2": 2, "3": 3, "4": 4,                          # numeric
        "healthy": 0, "doubtful": 1, "minimal": 2,                         # Kaggle strings
        "moderate": 3, "severe": 4,
        "grade_0": 0, "grade_1": 1, "grade_2": 2, "grade_3": 3, "grade_4": 4,  # prefixed
    }

    KOA_GRADE_NAMES = [
        "Healthy (KL0)", "Doubtful (KL1)", "Minimal (KL2)",
        "Moderate (KL3)", "Severe (KL4)",
    ]
    KOP_CLASS_NAMES = ["Normal", "Osteoporosis"]

    # ─────────────────────────────────────────────────────────────────────────
    # Training
    # ─────────────────────────────────────────────────────────────────────────
    EPOCHS                  = 50
    LEARNING_RATE           = 1e-4
    WEIGHT_DECAY            = 1e-4
    EARLY_STOPPING_PATIENCE = 7
    SAVE_EVERY_N_EPOCHS     = 5
    LABEL_SMOOTHING         = 0.1   # For KOA CE loss (helps Grade 1/2 confusion)

    # Multi-task loss weighting
    ALPHA = 0.3   # Weight for binary KOP loss  (easier task)
    BETA  = 0.7   # Weight for 5-class KOA loss (harder task)

    # ─────────────────────────────────────────────────────────────────────────
    # Pseudo-labeling
    # ─────────────────────────────────────────────────────────────────────────
    PSEUDO_CONFIDENCE_THRESHOLD = 0.85   # Keep only high-confidence predictions

    # ─────────────────────────────────────────────────────────────────────────
    # Augmentation (applied to training set only)
    # ─────────────────────────────────────────────────────────────────────────
    AUG_ROTATION        = 15
    AUG_HORIZONTAL_FLIP = 0.5
    AUG_BRIGHTNESS      = 0.2
    AUG_CONTRAST        = 0.2

    # ─────────────────────────────────────────────────────────────────────────
    # Model
    # ─────────────────────────────────────────────────────────────────────────
    BACKBONE = "efficientnet_b3"
    DROPOUT  = 0.3

    # ImageNet statistics (used by pretrained backbones)
    NORM_MEAN = [0.485, 0.456, 0.406]
    NORM_STD  = [0.229, 0.224, 0.225]

    # ─────────────────────────────────────────────────────────────────────────
    # CLAHE preprocessing
    # ─────────────────────────────────────────────────────────────────────────
    CLAHE_CLIP_LIMIT = 2.0
    CLAHE_TILE_GRID  = (8, 8)

    # ─────────────────────────────────────────────────────────────────────────
    # Reproducibility
    # ─────────────────────────────────────────────────────────────────────────
    SEED = 42


# Finalise device outside class (staticmethod can't reference class directly)
Config.DEVICE = Config.get_device()


if __name__ == "__main__":
    print(f"Project root : {Config.PROJECT_ROOT}")
    print(f"Device       : {Config.DEVICE}")
    print(f"KOA raw      : {Config.KOA_RAW}")
    print(f"KOP raw      : {Config.KOP_RAW}")
