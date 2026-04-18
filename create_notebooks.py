"""
create_notebooks.py — Generate all project Jupyter notebooks.

Run this script ONCE after setting up the environment:
    python create_notebooks.py

This creates the .ipynb files inside the notebooks/ directory.
"""

import json
import sys
from pathlib import Path

try:
    import nbformat
    from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
except ImportError:
    print("ERROR: nbformat not installed.")
    print("  Run: pip install nbformat")
    sys.exit(1)

ROOT      = Path(__file__).parent.resolve()
NB_DIR    = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def nb(cells) -> nbformat.NotebookNode:
    n = new_notebook()
    n.cells = cells
    n.metadata = {
        "kernelspec": {
            "display_name": "knee_research",
            "language"    : "python",
            "name"        : "knee_research",
        },
        "language_info": {"name": "python", "version": "3.10.0"},
    }
    return n


def md(text: str)  -> nbformat.NotebookNode: return new_markdown_cell(text)
def code(text: str) -> nbformat.NotebookNode: return new_code_cell(text)


def save_nb(notebook, filename: str):
    path = NB_DIR / filename
    with open(path, "w") as f:
        nbformat.write(notebook, f)
    print(f"  ✓ {filename}")


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 0 — Environment Check
# ─────────────────────────────────────────────────────────────────────────────

def nb_00():
    cells = [
        md("# 00 — Environment Check\nVerify all dependencies are installed and the device is correctly detected."),
        code("""
import sys
print(f"Python: {sys.version}")
"""),
        code("""
import torch
print(f"PyTorch version : {torch.__version__}")
print(f"MPS available   : {torch.backends.mps.is_available()}")
print(f"MPS built       : {torch.backends.mps.is_built()}")
print(f"CUDA available  : {torch.cuda.is_available()}")

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("\\n✓ Using Apple Silicon GPU (MPS)")
elif torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"\\n✓ Using CUDA GPU: {torch.cuda.get_device_name(0)}")
else:
    device = torch.device("cpu")
    print("\\n⚠ Using CPU (training will be slow)")
"""),
        code("""
# Test MPS with a small tensor operation
import torch
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
x = torch.randn(100, 100).to(device)
y = x @ x.T
print(f"✓ Tensor computation on {device}: output shape {y.shape}")
"""),
        code("""
# Check all required packages
packages = [
    ("cv2",         "opencv-python"),
    ("timm",        "timm"),
    ("PIL",         "Pillow"),
    ("sklearn",     "scikit-learn"),
    ("matplotlib",  "matplotlib"),
    ("seaborn",     "seaborn"),
    ("tqdm",        "tqdm"),
    ("nbformat",    "nbformat"),
]

all_ok = True
for module, pkg in packages:
    try:
        __import__(module)
        print(f"  ✓ {pkg}")
    except ImportError:
        print(f"  ✗ {pkg} — install with: pip install {pkg}")
        all_ok = False

print("\\n" + ("✓ All packages OK!" if all_ok else "✗ Some packages missing — see above"))
"""),
        code("""
# Verify src/ is importable
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))

from src.config import Config
print(f"✓ Config loaded")
print(f"  Project root : {Config.PROJECT_ROOT}")
print(f"  Device       : {Config.DEVICE}")
print(f"  KOA raw      : {Config.KOA_RAW}")
print(f"  KOP raw      : {Config.KOP_RAW}")
"""),
        code("""
# Check dataset folders exist
from src.config import Config
for name, path in [
    ("KOA raw", Config.KOA_RAW),
    ("KOP raw", Config.KOP_RAW),
]:
    exists = path.exists()
    icon   = "✓" if exists else "✗ (place data here)"
    print(f"  {icon} {name}: {path}")
"""),
        md("""
## ✅ Next Steps

If all checks pass, move to:
- **01_data_exploration.ipynb** — explore and visualise your datasets

If data folders are missing, run:
```
python ../setup_dirs.py
```
Then download datasets as instructed.
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 1 — Data Exploration
# ─────────────────────────────────────────────────────────────────────────────

def nb_01():
    cells = [
        md("# 01 — Data Exploration\n\nVisualise class distributions and sample images for both datasets."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))

from src.config import Config
from src.utils import get_image_paths, plot_class_distribution
from src.dataset import BinaryKOPDataset, KOADataset, get_transforms, CLAHEPreprocessor
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from collections import Counter
"""),
        md("## KOA Dataset"),
        code("""
# Count images per KL grade
koa_root = Config.KOA_RAW
counts = {}
for split in ["train", "val", "test"]:
    split_dir = koa_root / split
    if not split_dir.exists():
        print(f"  ⚠ {split} split not found: {split_dir}")
        continue
    split_counts = {}
    for folder in sorted(split_dir.iterdir()):
        if folder.is_dir() and folder.name.lower() in Config.KOA_FOLDER_MAP:
            n = len(get_image_paths(folder, recursive=False))
            split_counts[folder.name] = n
    counts[split] = split_counts
    print(f"  {split}: {split_counts}  (total={sum(split_counts.values())})")
"""),
        code("""
# Plot KOA distribution (train split)
if "train" in counts:
    plot_class_distribution(
        counts["train"],
        title="KOA Training Set — Class Distribution",
        save_path=Config.RESULTS_DIR / "phase1_teacher" / "koa_distribution.png",
    )
"""),
        md("## KOP Dataset"),
        code("""
# Count KOP images
kop_root = Config.KOP_RAW
for split in ["train", "val", "test"]:
    split_dir = kop_root / split
    if not split_dir.exists():
        print(f"  ⚠ {split} not found")
        continue
    n_normal = len(get_image_paths(split_dir / "normal"))
    n_osteo  = len(get_image_paths(split_dir / "osteoporosis"))
    print(f"  {split}: normal={n_normal}  osteoporosis={n_osteo}  total={n_normal+n_osteo}")
"""),
        code("""
# Plot KOP distribution
from src.utils import plot_class_distribution
kop_train = Config.KOP_RAW / "train"
if kop_train.exists():
    kop_counts = {
        "normal"       : len(get_image_paths(kop_train / "normal")),
        "osteoporosis" : len(get_image_paths(kop_train / "osteoporosis")),
    }
    plot_class_distribution(kop_counts, title="Binary KOP — Class Distribution")
"""),
        md("## Sample Images — With vs Without CLAHE"),
        code("""
# Display sample images before and after CLAHE
clahe = CLAHEPreprocessor()

# Try to find a sample image from KOP
sample_dirs = [
    Config.KOP_RAW / "train" / "normal",
    Config.KOP_RAW / "train" / "osteoporosis",
    Config.KOA_RAW / "train" / "0",
]

sample_path = None
for d in sample_dirs:
    imgs = get_image_paths(d, recursive=False)
    if imgs:
        sample_path = imgs[0]
        break

if sample_path:
    img_orig = Image.open(sample_path).convert("RGB")
    img_clahe = clahe(img_orig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(img_orig)
    axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(img_clahe)
    axes[1].set_title("After CLAHE"); axes[1].axis("off")
    plt.suptitle(f"CLAHE Effect — {sample_path.name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(Config.RESULTS_DIR / "phase1_teacher" / "clahe_comparison.png", dpi=150)
    plt.show()
else:
    print("No sample image found. Download datasets first.")
"""),
        md("## Pixel Intensity Distribution"),
        code("""
# Compare pixel distributions before/after CLAHE
if sample_path:
    import numpy as np
    arr_orig  = np.array(img_orig.convert("L"))
    arr_clahe = np.array(img_clahe.convert("L"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(arr_orig.flatten(),  bins=64, color="#3498db", alpha=0.8)
    axes[0].set_title("Pixel Distribution — Original")
    axes[0].set_xlabel("Intensity"); axes[0].set_ylabel("Count")

    axes[1].hist(arr_clahe.flatten(), bins=64, color="#e74c3c", alpha=0.8)
    axes[1].set_title("Pixel Distribution — After CLAHE")
    axes[1].set_xlabel("Intensity")

    plt.tight_layout()
    plt.show()
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 2 — Train Teacher
# ─────────────────────────────────────────────────────────────────────────────

def nb_02():
    cells = [
        md("# 02 — Train Binary KOP Teacher Model\n\n"
           "Trains EfficientNet-B3/B4 for binary KOP classification (Normal / Osteoporosis). "
           "This teacher is used to generate pseudo-labels in the next phase."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))

from src.config import Config
from src.utils import set_all_seeds
set_all_seeds(Config.SEED)
print(f"Device: {Config.DEVICE}")
"""),
        md("## Run Training\nYou can adjust epochs/batch_size here, "
           "or run: `python src/train_teacher.py` from the terminal."),
        code("""
# Option A — run inline (captures live output)
import argparse
from src.train_teacher import train_teacher

args = argparse.Namespace(
    epochs     = Config.EPOCHS,
    batch_size = Config.BATCH_SIZE,
    lr         = Config.LEARNING_RATE,
    wd         = Config.WEIGHT_DECAY,
    patience   = Config.EARLY_STOPPING_PATIENCE,
    seed       = Config.SEED,
    backbone   = Config.TEACHER_BACKBONE,
    no_pretrain = False,
)

model, history = train_teacher(args)
"""),
        md("## Plot Training History"),
        code("""
from src.utils import plot_training_history
plot_training_history(history, title="Binary KOP Teacher — Training History")
"""),
        md("## Evaluate on Test Set"),
        code("""
from src.dataset import BinaryKOPDataset, get_transforms
from src.evaluate import evaluate_single_task
from torch.utils.data import DataLoader

test_ds     = BinaryKOPDataset(Config.KOP_RAW, split="test", transform=get_transforms("val"))
test_loader = DataLoader(test_ds, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=0)

from src.utils import load_checkpoint
from src.models import BinaryKOPTeacher
import torch
teacher_ckpt_path = Config.CHECKPOINT_DIR / "teacher" / "best.pth"
teacher_ckpt = torch.load(teacher_ckpt_path, map_location="cpu")
teacher_backbone = teacher_ckpt.get("backbone", Config.TEACHER_BACKBONE)
best_model = BinaryKOPTeacher(pretrained=False, backbone_name=teacher_backbone).to(Config.DEVICE)
load_checkpoint(teacher_ckpt_path, best_model, device=Config.DEVICE)

metrics = evaluate_single_task(best_model, test_loader, Config.DEVICE, task="kop")
from src.evaluate import print_metrics
print_metrics(metrics)
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 3 — Pseudo-Labeling
# ─────────────────────────────────────────────────────────────────────────────

def nb_03():
    cells = [
        md("# 03 — Pseudo-Label Generation\n\n"
           "Run the trained teacher on KOA images to generate binary KOP pseudo-labels. "
           "Only predictions above the confidence threshold are kept."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))
from src.config import Config
"""),
        code("""
# Generate pseudo-labels (or run: python src/pseudo_label.py)
import argparse
from src.pseudo_label import generate_pseudo_labels

args = argparse.Namespace(
    threshold  = Config.PSEUDO_CONFIDENCE_THRESHOLD,
    split      = "all",
    batch_size = Config.BATCH_SIZE,
    seed       = Config.SEED,
)
pseudo_labels = generate_pseudo_labels(args)
"""),
        md("## Visualise Confidence Distribution"),
        code("""
import json
import matplotlib.pyplot as plt
import numpy as np

with open(Config.PSEUDO_LABELS_PATH) as f:
    pl = json.load(f)

confs = [v["confidence"] for v in pl.values()]
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(confs, bins=30, color="#3498db", edgecolor="white")
ax.axvline(Config.PSEUDO_CONFIDENCE_THRESHOLD, color="red", ls="--",
           label=f"Threshold={Config.PSEUDO_CONFIDENCE_THRESHOLD}")
ax.set_xlabel("Confidence"); ax.set_ylabel("Count")
ax.set_title("Pseudo-Label Confidence Distribution"); ax.legend()
plt.tight_layout()
plt.savefig(Config.RESULTS_DIR / "phase1_teacher" / "pseudo_label_confidence.png", dpi=150)
plt.show()
print(f"Total pseudo-labels: {len(pl)}")
print(f"Normal: {sum(1 for v in pl.values() if v['label']==0)}")
print(f"Osteoporosis: {sum(1 for v in pl.values() if v['label']==1)}")
"""),
        md("## Distribution by KL Grade"),
        code("""
from collections import defaultdict

by_grade = defaultdict(lambda: {"n":0, "osteo":0})
for v in pl.values():
    g = v["koa_grade"]
    by_grade[g]["n"] += 1
    by_grade[g]["osteo"] += v["label"]

print("KL Grade | Total | Normal | Osteo")
print("-" * 40)
for g in sorted(by_grade.keys()):
    total = by_grade[g]["n"]
    osteo = by_grade[g]["osteo"]
    normal = total - osteo
    name = Config.KOA_GRADE_NAMES[g]
    print(f"{name:20s} | {total:5d} | {normal:6d} | {osteo:5d}")
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 4 — Baseline Experiments
# ─────────────────────────────────────────────────────────────────────────────

def nb_04():
    cells = [
        md("# 04 — Baseline Experiments\n\n"
           "Train single-task KOA classifiers (including EfficientNet-B4) for the paper comparison table."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))
from src.config import Config
from src.utils import set_all_seeds
set_all_seeds(Config.SEED)
"""),
        md("## Train All Baselines\n> This cell takes several hours. "
           "You can also run: `python src/train_baselines.py`"),
        code("""
from src.train_baselines import train_baselines
results = train_baselines()
"""),
        md("## Train Only EfficientNet-B4 (Optional)"),
        code("""
import argparse
from src.train_baselines import train_baselines

b4_args = argparse.Namespace(
    model="efficientnet_b4",
    epochs=Config.EPOCHS,
    batch_size=Config.BATCH_SIZE,
    lr=Config.LEARNING_RATE,
    wd=Config.WEIGHT_DECAY,
    patience=Config.EARLY_STOPPING_PATIENCE,
    seed=Config.SEED,
)
_ = train_baselines(b4_args)
"""),
        md("## View Results Table"),
        code("""
import json
from src.evaluate import print_results_table

results_path = Config.RESULTS_DIR / "phase2_baselines" / "all_baseline_results.json"
if results_path.exists():
    with open(results_path) as f:
        results = json.load(f)
    print_results_table(results)
else:
    print("No results found. Train baselines first.")
"""),
        md("## Training Curves"),
        code("""
import json, matplotlib.pyplot as plt
from src.utils import plot_training_history

ckpt_dir = Config.CHECKPOINT_DIR / "baselines"
for backbone_dir in sorted(ckpt_dir.iterdir()):
    hist_path = backbone_dir / "history.json"
    if hist_path.exists():
        with open(hist_path) as f:
            h = json.load(f)
        plot_training_history(h, title=f"Baseline: {backbone_dir.name}")
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 5 — Multi-Task Training
# ─────────────────────────────────────────────────────────────────────────────

def nb_05():
    cells = [
        md("# 05 — Multi-Task Model Training\n\n"
           "Train EfficientNet-B3/B4 + CBAM with dual heads (binary KOP + 5-class KOA)."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))
from src.config import Config
from src.utils import set_all_seeds
set_all_seeds(Config.SEED)
print(f"Device: {Config.DEVICE}")
print(f"Pseudo-labels found: {Config.PSEUDO_LABELS_PATH.exists()}")
"""),
        code("""
# Run training (or: python src/train_multitask.py)
import argparse
from src.train_multitask import train_multitask

args = argparse.Namespace(
    epochs=Config.EPOCHS,
    batch_size=Config.BATCH_SIZE,
    lr=Config.LEARNING_RATE,
    wd=Config.WEIGHT_DECAY,
    alpha=Config.ALPHA,
    beta=Config.BETA,
    patience=Config.EARLY_STOPPING_PATIENCE,
    seed=Config.SEED,
    resume=None,
    backbone=Config.BACKBONE,
    dropout=Config.DROPOUT,
    freeze_backbone_epochs=2,
    backbone_lr_scale=0.2,
    kop_loss_mode="confidence_weighted_ce",
    kop_confidence_power=Config.MULTITASK_KOP_CONFIDENCE_POWER,
    kop_positive_boost=Config.MULTITASK_KOP_POSITIVE_BOOST,
    min_kop_positive_rate_warn=0.05,
    use_weighted_sampler=Config.MULTITASK_USE_WEIGHTED_SAMPLER,
)
model, history = train_multitask(args)
"""),
        md("## Optional: Optuna Tuning (Short Run)"),
        code("""
import argparse
from src.tune_multitask_optuna import run_tuning

tune_args = argparse.Namespace(
    trials=10,
    epochs=8,
    patience=3,
    timeout=0,
    seed=Config.SEED,
    study_name="multitask_qwk_tuning",
    storage="",
    num_workers=Config.NUM_WORKERS,
    backbones="efficientnet_b3,efficientnet_b4",
)

run_tuning(tune_args)
"""),
        md("## Live Monitoring\n"
           "Open a terminal and run TensorBoard (if you add TB logging later):\n"
           "```\ntensorboard --logdir logs/tensorboard\n```"),
        code("""
# Plot history from saved JSON
import json
from src.utils import plot_training_history

hist_path = Config.CHECKPOINT_DIR / "multitask" / "history.json"
if hist_path.exists():
    with open(hist_path) as f:
        h = json.load(f)
    plot_training_history(h, title="Multi-Task Model — Training History")
else:
    print("No history found yet.")
"""),
        md("## Best Model Checkpoint Info"),
        code("""
import torch
ckpt_path = Config.CHECKPOINT_DIR / "multitask" / "best.pth"
if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location="cpu")
    print(f"Best epoch    : {ckpt.get('epoch')}")
    print(f"Val KOA QWK   : {ckpt.get('val_koa_qwk', 0):.4f}")
    print(f"Val KOA Acc   : {ckpt.get('val_koa_acc', 0):.2f}%")
    print(f"Val KOP Acc   : {ckpt.get('val_kop_acc', 0):.2f}%")
else:
    print("No checkpoint found. Train the model first.")
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 6 — XAI Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

def nb_06():
    cells = [
        md("# 06 — XAI: Grad-CAM & Clinical Attention Score\n\n"
           "Generate and visualise Grad-CAM heatmaps for both KOP and KOA heads. "
           "Compute the Clinical Attention Score (CAS) — our novel interpretability metric."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))
from src.config import Config
from src.utils import set_all_seeds
set_all_seeds(Config.SEED)
"""),
        code("""
# Load multi-task model
import torch
from src.models import MultiTaskKneeModel
from src.utils import load_checkpoint

ckpt_path = Config.CHECKPOINT_DIR / "multitask" / "best.pth"
if ckpt_path.exists():
    ckpt_meta = torch.load(ckpt_path, map_location="cpu")
    mt_backbone = ckpt_meta.get("backbone", Config.BACKBONE)
    model = MultiTaskKneeModel(backbone_name=mt_backbone, pretrained=False).to(Config.DEVICE)
    ckpt = load_checkpoint(ckpt_path, model, device=Config.DEVICE)
    model.eval()
    print(f"✓ Backbone: {mt_backbone}")
    print(f"✓ Model loaded from epoch {ckpt.get('epoch')}")
else:
    print("✗ Checkpoint not found. Train multi-task model first.")
"""),
        md("## Grad-CAM on a Single Image"),
        code("""
from src.dataset import DualLabelDataset, get_transforms
from src.gradcam import MultiTaskGradCAM, clinical_attention_score, plot_gradcam_comparison
from src.utils import get_image_paths
import numpy as np
from PIL import Image
import torch

# Load one test sample
try:
    ds = DualLabelDataset(
        koa_root=Config.KOA_RAW,
        pseudo_labels_path=Config.PSEUDO_LABELS_PATH,
        split="test",
        transform=get_transforms("val"),
    )
    sample = ds[0]
    img_tensor  = sample["image"].unsqueeze(0).to(Config.DEVICE)
    kop_lbl     = int(sample["kop_label"].item())
    koa_lbl     = int(sample["koa_label"].item())

    # Generate Grad-CAM
    gradcam = MultiTaskGradCAM(model)
    kop_cam, koa_cam = gradcam.generate(img_tensor)

    # Compute CAS
    kop_cas = clinical_attention_score(kop_cam)
    koa_cas = clinical_attention_score(koa_cam)
    print(f"KOP CAS: {kop_cas:.3f}  |  KOA CAS: {koa_cas:.3f}")

    # Denormalise image for display
    img_np = sample["image"].permute(1, 2, 0).numpy()
    mean = np.array(Config.NORM_MEAN); std = np.array(Config.NORM_STD)
    img_np = np.clip(std * img_np + mean, 0, 1)

    # Plot
    plot_gradcam_comparison(img_np, kop_cam, koa_cam, kop_lbl, koa_lbl, kop_cas, koa_cas)
    gradcam.cleanup()

except (RuntimeError, FileNotFoundError) as e:
    print(f"Error: {e}")
"""),
        md("## Full Batch Analysis — Clinical Attention Score"),
        code("""
# Run full CAS analysis (or: python src/gradcam.py)
import argparse
from src.gradcam import run_gradcam_analysis

args = argparse.Namespace(num_samples=50, split="test", seed=Config.SEED)
results = run_gradcam_analysis(args)
"""),
        md("## View Saved Visualisations"),
        code("""
from IPython.display import Image as IPImage, display
import glob

xai_dir = Config.RESULTS_DIR / "phase4_xai"
for img_path in sorted(xai_dir.glob("gradcam_sample_*.png"))[:5]:
    print(img_path.name)
    display(IPImage(filename=str(img_path), width=800))
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 7 — Results Analysis
# ─────────────────────────────────────────────────────────────────────────────

def nb_07():
    cells = [
        md("# 07 — Results Analysis & Paper Figures\n\n"
           "Generate all publication-quality figures and the final comparison tables."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))
from src.config import Config
from src.visualize_results import generate_all_figures
"""),
        code("""
# Generate all paper figures
generate_all_figures()
"""),
        md("## Final Comparison Table"),
        code("""
import json
from src.evaluate import print_results_table

    # Combine baselines + multitask results
all_results = []

# Baselines
bl_path = Config.RESULTS_DIR / "phase2_baselines" / "all_baseline_results.json"
if bl_path.exists():
    with open(bl_path) as f:
        all_results.extend(json.load(f))

# Multi-task model
mt_path = Config.RESULTS_DIR / "phase3_multitask" / "experiment_log.json"
if mt_path.exists():
    with open(mt_path) as f:
        log = json.load(f)
    koa = log.get("results", {}).get("koa", {})
    cfg = log.get("config", {})
    backbone = cfg.get("backbone", Config.BACKBONE)
    if koa:
        all_results.append({
            "name"     : f"Ours ({backbone} + CBAM, Multi-task)",
            "accuracy" : koa.get("accuracy", 0),
            "macro_f1" : koa.get("macro_f1", 0),
            "qwk"      : koa.get("qwk", 0),
            "params_m" : 11.2,
        })

if all_results:
    print_results_table(all_results)
else:
    print("No results found. Train models first.")
"""),
        md("## Ensemble KOA Results"),
        code("""
ens_path = Config.RESULTS_DIR / "phase3_multitask" / "koa_ensemble_results.json"
if ens_path.exists():
    with open(ens_path) as f:
        ens = json.load(f)
    ens_m = ens.get("ensemble", {})
    print("Ensemble models:", ", ".join(ens.get("models", [])))
    print(f"Ensemble KOA Accuracy: {100*ens_m.get('accuracy', 0):.2f}%")
    print(f"Ensemble KOA QWK     : {ens_m.get('qwk', 0):.4f}")
else:
    print("Run: python src/ensemble_koa.py --models efficientnet_b4,densenet121,multitask")
"""),
        md("## Ablation Study Table"),
        code("""
abl_path = Config.RESULTS_DIR / "phase3_multitask" / "ablation_results.json"
if abl_path.exists():
    with open(abl_path) as f:
        abl = json.load(f)
    print("\\nABLATION STUDY:")
    print_results_table(abl)
else:
    print("Run: python src/ablation.py  first.")
"""),
        md("## Clinical Attention Score Summary"),
        code("""
cas_path = Config.RESULTS_DIR / "phase4_xai" / "cas_results.json"
if cas_path.exists():
    with open(cas_path) as f:
        cas = json.load(f)
    print(f"Clinical Attention Score (n={cas['num_samples']})")
    print(f"  KOP: {cas['kop_cas_mean']:.3f} ± {cas['kop_cas_std']:.3f}")
    print(f"  KOA: {cas['koa_cas_mean']:.3f} ± {cas['koa_cas_std']:.3f}")
else:
    print("Run: python src/gradcam.py  first.")
"""),
        md("## Statistical Significance"),
        code("""
# Paired t-test: multi-task model vs best baseline
from scipy import stats
import numpy as np

print("Note: You need per-sample accuracy arrays for a proper paired test.")
print("As a proxy, we can simulate based on reported metrics.")
print("For the real test, save per-sample predictions in evaluate_single_task()")
print("and call: stats.ttest_rel(baseline_correct, multitask_correct)")
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Notebook 8 — Tuning + Ensemble
# ─────────────────────────────────────────────────────────────────────────────

def nb_08():
    cells = [
        md("# 08 — Hyperparameter Tuning & Ensemble\n\n"
           "Run Optuna tuning (B3/B4), retrain with best params, and evaluate KOA ensemble."),
        code("""
import sys
from pathlib import Path
sys.path.insert(0, str(Path().resolve().parent))

import json
from src.config import Config
"""),
        md("## Run Optuna (B3 + B4 search)"),
        code("""
import argparse
from src.tune_multitask_optuna import run_tuning

args = argparse.Namespace(
    trials=20,
    epochs=10,
    patience=3,
    timeout=0,
    seed=Config.SEED,
    study_name="multitask_qwk_tuning",
    storage="",
    num_workers=Config.NUM_WORKERS,
    backbones="efficientnet_b3,efficientnet_b4",
)
run_tuning(args)
"""),
        md("## Read Best Params"),
        code("""
best_path = Config.RESULTS_DIR / "phase3_multitask" / "optuna_best_params.json"
if best_path.exists():
    with open(best_path) as f:
        best = json.load(f)
    print(f"Best KOA QWK: {best.get('best_value', 0):.4f}")
    print("Best params:")
    for k, v in best.get("best_params", {}).items():
        print(f"  {k}: {v}")
else:
    print("No Optuna results found. Run tuning cell first.")
"""),
        md("## Train Multi-task Model with Best Params"),
        code("""
import argparse
from src.train_multitask import train_multitask

best_path = Config.RESULTS_DIR / "phase3_multitask" / "optuna_best_params.json"
if best_path.exists():
    with open(best_path) as f:
        best = json.load(f).get("best_params", {})

    args = argparse.Namespace(
        epochs=Config.EPOCHS,
        batch_size=best.get("batch_size", Config.BATCH_SIZE),
        lr=best.get("lr", Config.LEARNING_RATE),
        wd=best.get("wd", Config.WEIGHT_DECAY),
        alpha=best.get("alpha", Config.ALPHA),
        beta=1.0 - best.get("alpha", Config.ALPHA),
        patience=Config.EARLY_STOPPING_PATIENCE,
        seed=Config.SEED,
        resume=None,
        backbone=best.get("backbone", Config.BACKBONE),
        dropout=best.get("dropout", Config.DROPOUT),
        freeze_backbone_epochs=best.get("freeze_backbone_epochs", 2),
        backbone_lr_scale=best.get("backbone_lr_scale", 0.2),
        kop_loss_mode=best.get("kop_loss_mode", "confidence_weighted_ce"),
        kop_confidence_power=best.get("kop_confidence_power", Config.MULTITASK_KOP_CONFIDENCE_POWER),
        kop_positive_boost=best.get("kop_positive_boost", Config.MULTITASK_KOP_POSITIVE_BOOST),
        min_kop_positive_rate_warn=0.05,
        use_weighted_sampler=best.get("use_weighted_sampler", Config.MULTITASK_USE_WEIGHTED_SAMPLER),
    )
    _ = train_multitask(args)
else:
    print("No Optuna best params found. Run tuning first.")
"""),
        md("## KOA Ensemble Evaluation"),
        code("""
import argparse
from src.ensemble_koa import run_ensemble

args = argparse.Namespace(
    models="efficientnet_b4,densenet121,multitask",
    batch_size=Config.BATCH_SIZE,
    save_json=True,
)
run_ensemble(args)
"""),
    ]
    return nb(cells)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  Creating Jupyter Notebooks")
    print(f"  Output: {NB_DIR}")
    print("=" * 60 + "\n")

    notebooks = [
        ("00_environment_check.ipynb",   nb_00()),
        ("01_data_exploration.ipynb",    nb_01()),
        ("02_train_teacher.ipynb",       nb_02()),
        ("03_pseudo_labeling.ipynb",     nb_03()),
        ("04_baseline_experiments.ipynb",nb_04()),
        ("05_multitask_training.ipynb",  nb_05()),
        ("06_xai_gradcam.ipynb",         nb_06()),
        ("07_results_analysis.ipynb",    nb_07()),
        ("08_tuning_ensemble.ipynb",     nb_08()),
    ]

    for filename, notebook in notebooks:
        save_nb(notebook, filename)

    print(f"\n✓ {len(notebooks)} notebooks created in: {NB_DIR}")
    print("\nNext steps:")
    print("  1. Activate environment: conda activate knee_research")
    print("  2. Register kernel     : python -m ipykernel install --user --name=knee_research --display-name 'knee_research'")
    print("  3. Start Jupyter       : jupyter lab")
    print("  4. Open               : notebooks/00_environment_check.ipynb\n")


if __name__ == "__main__":
    main()
