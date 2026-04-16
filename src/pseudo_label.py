"""
src/pseudo_label.py — Phase 4: Generate binary KOP pseudo-labels for KOA images.

Loads the best teacher checkpoint, runs inference on all KOA images,
and saves a JSON file mapping image paths to {label, confidence, koa_grade}.

Only images whose maximum softmax probability meets PSEUDO_CONFIDENCE_THRESHOLD
are included. This ensures pseudo-labels are reliable enough for training.

Usage:
    python src/pseudo_label.py
    python src/pseudo_label.py --threshold 0.90 --split all
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import KOADataset, get_transforms
from src.models import BinaryKOPTeacher
from src.utils import load_checkpoint, set_all_seeds


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Generate binary KOP pseudo-labels for KOA images")
    p.add_argument("--threshold", type=float, default=Config.PSEUDO_CONFIDENCE_THRESHOLD,
                   help="Minimum softmax confidence to accept a pseudo-label")
    p.add_argument("--split", type=str, default="all", choices=["train", "val", "test", "all"],
                   help="Which KOA split(s) to label. 'all' processes train+val+test")
    p.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE)
    p.add_argument("--seed",       type=int, default=Config.SEED)
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def generate_pseudo_labels(args=None):
    if args is None:
        args = parse_args()

    set_all_seeds(args.seed)
    device = Config.DEVICE

    print("\n" + "=" * 60)
    print("  Phase 4: Pseudo-Label Generation")
    print("=" * 60)
    print(f"  Device      : {device}")
    print(f"  Threshold   : {args.threshold}")
    print(f"  Split(s)    : {args.split}\n")

    # ── Load teacher ──────────────────────────────────────────────────────────
    teacher_ckpt = Config.CHECKPOINT_DIR / "teacher" / "best.pth"
    if not teacher_ckpt.exists():
        print(f"✗ Teacher checkpoint not found: {teacher_ckpt}")
        print("  Run: python src/train_teacher.py  first.")
        sys.exit(1)

    teacher = BinaryKOPTeacher(pretrained=False).to(device)
    ckpt    = load_checkpoint(teacher_ckpt, teacher, device=device)
    teacher.eval()
    print(f"  Teacher loaded from epoch {ckpt.get('epoch', '?')} "
          f"(Val acc: {ckpt.get('val_acc', 0):.2f}%)\n")

    # ── Determine splits ──────────────────────────────────────────────────────
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]

    all_pseudo: dict = {}

    for split in splits:
        print(f"  Processing KOA split: {split}")
        try:
            ds = KOADataset(Config.KOA_RAW, split=split, transform=get_transforms("val"))
        except RuntimeError as e:
            print(f"  ⚠ Skipping {split}: {e}")
            continue

        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
        )

        accepted = 0
        with torch.no_grad():
            for images, koa_labels, paths in tqdm(loader, desc=f"  [{split}]", leave=False):
                images = images.to(device)
                logits = teacher(images)
                probs  = F.softmax(logits, dim=1)

                max_probs, preds = probs.max(dim=1)

                for i, path in enumerate(paths):
                    conf = max_probs[i].item()
                    pred = int(preds[i].item())
                    if conf >= args.threshold:
                        all_pseudo[path] = {
                            "label"     : pred,
                            "confidence": round(conf, 5),
                            "koa_grade" : int(koa_labels[i].item()),
                            "split"     : split,
                        }
                        accepted += 1

        print(f"    Accepted: {accepted:,} / {len(ds):,} "
              f"({100*accepted/max(len(ds),1):.1f}%)")

    # ── Statistics ────────────────────────────────────────────────────────────
    total   = len(all_pseudo)
    normal  = sum(1 for v in all_pseudo.values() if v["label"] == 0)
    osteo   = sum(1 for v in all_pseudo.values() if v["label"] == 1)

    print(f"\n  {'─'*50}")
    print(f"  Total pseudo-labels : {total:,}")
    print(f"  Normal              : {normal:,}  ({100*normal/max(total,1):.1f}%)")
    print(f"  Osteoporosis        : {osteo:,}  ({100*osteo/max(total,1):.1f}%)")

    print(f"\n  Distribution by KL grade:")
    by_grade: dict = defaultdict(lambda: {"n": 0, "osteo": 0})
    for v in all_pseudo.values():
        grade = v["koa_grade"]
        by_grade[grade]["n"] += 1
        by_grade[grade]["osteo"] += v["label"]

    for grade in sorted(by_grade.keys()):
        g     = by_grade[grade]
        total_g = g["n"]
        osteo_g = g["osteo"]
        normal_g = total_g - osteo_g
        print(f"    KL grade {grade}: total={total_g:,}  "
              f"normal={normal_g:,}  osteo={osteo_g:,}")

    # ── Confidence histogram ───────────────────────────────────────────────────
    confs = [v["confidence"] for v in all_pseudo.values()]
    if confs:
        print(f"\n  Confidence stats:")
        print(f"    Mean  : {np.mean(confs):.4f}")
        print(f"    Median: {np.median(confs):.4f}")
        print(f"    Min   : {np.min(confs):.4f}")
        print(f"    Max   : {np.max(confs):.4f}")

    # ── Save ──────────────────────────────────────────────────────────────────
    Config.PROCESSED_DATA.mkdir(parents=True, exist_ok=True)
    out_path = Config.PSEUDO_LABELS_PATH
    with open(out_path, "w") as f:
        json.dump(all_pseudo, f, indent=2)

    print(f"\n  ✓ Pseudo-labels saved → {out_path}")
    print(f"{'='*60}\n")

    return all_pseudo


if __name__ == "__main__":
    generate_pseudo_labels()
