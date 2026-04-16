# Walkthrough — Knee Research Project Codebase

## What Was Built

A complete, production-quality Python ML research project for **simultaneous binary knee osteoporosis (KOP) and 5-class knee osteoarthritis (KOA) classification** from a single X-ray image.

---

## Files Created

### Environment & Setup

| File | Purpose |
|------|---------|
| `environment.yml` | Conda environment `knee_research` (Python 3.10, PyTorch, timm, grad-cam, etc.) |
| `requirements.txt` | Pip-only fallback |
| `setup_dirs.py` | One-shot script that creates all 24 project directories |
| `create_notebooks.py` | Generates all 8 Jupyter notebooks via nbformat |
| `README.md` | Full step-by-step usage guide |

### Source Library (`src/`)

| File | Phase | What it does |
|------|-------|-------------|
| `config.py` | All | Single source of truth — paths, hyperparameters, device, class weights |
| `utils.py` | All | Seeds, checkpointing, EarlyStopping, class weighting, image dedup, plots |
| `dataset.py` | All | CLAHEPreprocessor, BinaryKOPDataset, KOADataset, DualLabelDataset, dataloader factory |
| `models.py` | All | CBAM, BinaryKOPTeacher, SingleTaskBaseline, MultiTaskKneeModel, MultiTaskLoss |
| `train_teacher.py` | 3 | Trains EfficientNet-B3 on binary KOP with checkpointing + early stopping |
| `pseudo_label.py` | 4 | Runs teacher on KOA images, saves high-confidence JSON pseudo-labels |
| `train_baselines.py` | 5 | Trains ResNet-50, VGG-19, DenseNet-121, EfficientNet-B3 single-task baselines |
| `train_multitask.py` | 6 | Trains full multi-task model, supports `--resume`, saves best by QWK |
| `evaluate.py` | All | Accuracy, Macro F1, QWK, Cohen's kappa, per-class metrics, confusion matrix |
| `gradcam.py` | 7 | GradCAM, MultiTaskGradCAM, Clinical Attention Score (novel IoU metric) |
| `ablation.py` | 8 | 4-config ablation: baseline → +CBAM → +MultiTask → full model |
| `visualize_results.py` | Final | Confusion matrices, bar charts, training curves, all paper figures |

### Notebooks (`notebooks/`)

| Notebook | Purpose |
|----------|---------|
| `00_environment_check.ipynb` | Verify device, imports, data paths |
| `01_data_exploration.ipynb` | Class distributions, CLAHE before/after, pixel histograms |
| `02_train_teacher.ipynb` | Interactive teacher training with live plots |
| `03_pseudo_labeling.ipynb` | Run pseudo-labeling, confidence distribution, grade breakdown |
| `04_baseline_experiments.ipynb` | Train and compare all 4 baselines |
| `05_multitask_training.ipynb` | Multi-task training, checkpoint inspection |
| `06_xai_gradcam.ipynb` | Grad-CAM visualization, Clinical Attention Score batch analysis |
| `07_results_analysis.ipynb` | Final comparison tables, all paper figures, statistical tests |

---

## Verification Results

```
✓ config   device=mps              ← Apple Silicon GPU detected
✓ utils    seeds set
✓ dataset  CLAHE (224×224) → (224×224)
✓ models   Teacher output [2, 2]
✓ models   MultiTask KOP=[2,2] KOA=[2,5]  params=10,323,601
✓ evaluate QWK=0.9158

=== ALL CHECKS PASSED ===
  Device : mps
  Python : 3.10.20
  PyTorch: 2.11.0
  timm   : 1.0.26
```

---

## How to Start (Right Now)

```bash
# 1. Open a terminal in the project folder, then activate environment:
/opt/anaconda3/bin/conda activate knee_research

# 2. Start Jupyter:
jupyter lab

# 3. Open the first notebook:
#    notebooks/00_environment_check.ipynb
```

> **Important**: Use `/opt/anaconda3/bin/conda activate` in your terminal — conda isn't on the default shell PATH on your Mac. After running it once, subsequent `conda` calls should work.

---

## After Downloading Datasets

Place datasets as shown, then run the pipeline in order:

```bash
# Phase 3 — Train teacher (~2-3 hours on M4)
python src/train_teacher.py

# Phase 4 — Pseudo-label KOA images (~15 min)
python src/pseudo_label.py

# Phase 5 — Baseline experiments (~6-8 hours)
python src/train_baselines.py

# Phase 6 — Multi-task model (~3-4 hours)
python src/train_multitask.py

# Phase 7 — Grad-CAM + CAS
python src/gradcam.py

# Phase 8 — Ablation study (~4-5 hours)
python src/ablation.py

# Final — All paper figures
python src/visualize_results.py
```

---

## Key Design Decisions

- **No hardcoded paths** — `config.py` auto-detects project root from `__file__`
- **MPS/CUDA/CPU fallback** — works on any hardware automatically
- **Dual naming support** — KOA folders can be `0/1/2/3/4` OR `healthy/doubtful/minimal/moderate/severe`
- **Resume training** — `train_multitask.py --resume path/to/checkpoint.pth`
- **Pure PyTorch GradCAM** — no external grad-cam library required for the core implementation
- **Clinical Attention Score** — novel IoU metric, no ground-truth annotation needed
