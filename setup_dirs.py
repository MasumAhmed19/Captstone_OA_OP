"""
setup_dirs.py — One-shot directory creation script.

Run this FIRST before anything else:
    python setup_dirs.py
"""
from pathlib import Path

# ── Project root = directory containing this script ───────────────────────────
ROOT = Path(__file__).parent.resolve()

DIRS = [
    # Raw data — user places downloaded datasets here
    "data/raw/KOA_kaggle/train",
    "data/raw/KOA_kaggle/val",
    "data/raw/KOA_kaggle/test",
    "data/raw/KOP_binary/train/normal",
    "data/raw/KOP_binary/train/osteoporosis",
    "data/raw/KOP_binary/val/normal",
    "data/raw/KOP_binary/val/osteoporosis",
    "data/raw/KOP_binary/test/normal",
    "data/raw/KOP_binary/test/osteoporosis",
    # Processed / dual-label data — auto-created by pipeline scripts
    "data/processed",
    "data/dual_label/train",
    "data/dual_label/val",
    "data/dual_label/test",
    # Model checkpoints
    "models/checkpoints/teacher",
    "models/checkpoints/baselines",
    "models/checkpoints/multitask",
    "models/final",
    # Results
    "results/phase1_teacher",
    "results/phase2_baselines",
    "results/phase3_multitask",
    "results/phase4_xai",
    "results/figures",
    # Logs
    "logs/tensorboard",
    # Notebooks output
    "notebooks",
]

def main():
    print("=" * 60)
    print("  Knee Research Project — Directory Setup")
    print("=" * 60)
    print(f"\n📁 Project root: {ROOT}\n")

    created, existed = 0, 0
    for d in DIRS:
        full = ROOT / d
        if full.exists():
            print(f"  ✓ EXISTS  {d}")
            existed += 1
        else:
            full.mkdir(parents=True, exist_ok=True)
            print(f"  ✚ CREATED {d}")
            created += 1

    print(f"\n{'─'*60}")
    print(f"  Created: {created}  |  Already existed: {existed}")
    print(f"{'─'*60}\n")

    print("📋 NEXT STEPS — Dataset Downloads:\n")
    print("  1. KAGGLE KOA dataset:")
    print("     URL: https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity")
    print(f"     → Extract into: {ROOT / 'data/raw/KOA_kaggle/'}")
    print("     Folder structure inside should be: train/, val/, test/")
    print("     Each subset must contain subfolders: 0/ 1/ 2/ 3/ 4/  (or healthy/doubtful/minimal/moderate/severe/)")
    print()
    print("  2. MENDELEY KOP dataset:")
    print("     URL: https://data.mendeley.com/datasets/fxjm8fb6mw/2")
    print(f"     → Extract images into: {ROOT / 'data/raw/KOP_binary/train/'}")
    print("     Subfolders: normal/ and osteoporosis/")
    print()
    print("  3. KAGGLE KOP dataset (optional, merge with Mendeley):")
    print("     URL: https://www.kaggle.com/datasets/stevepython/osteoporosis-knee-xray-dataset")
    print(f"     → Merge into same: {ROOT / 'data/raw/KOP_binary/'}")
    print()
    print("  After placing data, run: python src/utils.py  (to verify data detection)")
    print("  Then open:              notebooks/00_environment_check.ipynb")
    print()
    print("✅ Done!\n")


if __name__ == "__main__":
    main()
