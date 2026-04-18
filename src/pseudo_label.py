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
    p.add_argument("--target_osteo_ratio", type=float, default=Config.PSEUDO_TARGET_OSTEO_RATIO,
                   help="If accepted labels are imbalanced, add likely osteo samples to approach this ratio")
    p.add_argument("--min_osteo_confidence", type=float, default=Config.PSEUDO_MIN_OSTEO_CONFIDENCE,
                   help="Minimum p(osteo) for ratio-fill positive samples")
    p.add_argument("--allow_low_conf_ratio_fill", action="store_true",
                   default=Config.PSEUDO_ALLOW_LOW_CONF_RATIO_FILL,
                   help="If needed, complete ratio fill with top p(osteo) samples below min_osteo_confidence")
    p.add_argument("--disable_ratio_fill", action="store_true",
                   help="Disable imbalance correction and keep strict threshold-only pseudo labels")
    p.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                   help="Label data/preprocessed/KOA_kaggle")
    p.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                   help="Label data/raw/KOA_kaggle")
    p.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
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

    koa_root = Config.get_koa_data_dir(use_preprocessed=args.use_preprocessed)
    print(f"  KOA root    : {koa_root}")

    # ── Load teacher ──────────────────────────────────────────────────────────
    teacher_ckpt = Config.CHECKPOINT_DIR / "teacher" / "best.pth"
    if not teacher_ckpt.exists():
        print(f"✗ Teacher checkpoint not found: {teacher_ckpt}")
        print("  Run: python src/train_teacher.py  first.")
        sys.exit(1)

    teacher_meta = torch.load(teacher_ckpt, map_location="cpu")
    teacher_backbone = teacher_meta.get("backbone", Config.TEACHER_BACKBONE)

    teacher = BinaryKOPTeacher(pretrained=False, backbone_name=teacher_backbone).to(device)
    ckpt    = load_checkpoint(teacher_ckpt, teacher, device=device)
    teacher.eval()
    print(f"  Teacher backbone: {teacher_backbone}")
    print(f"  Teacher loaded from epoch {ckpt.get('epoch', '?')} "
          f"(Val acc: {ckpt.get('val_acc', 0):.2f}%)\n")

    # ── Determine splits ──────────────────────────────────────────────────────
    splits = ["train", "val", "test"] if args.split == "all" else [args.split]

    all_pseudo: dict = {}

    for split in splits:
        print(f"  Processing KOA split: {split}")
        try:
            ds = KOADataset(koa_root, split=split, transform=get_transforms("val"))
        except RuntimeError as e:
            print(f"  ⚠ Skipping {split}: {e}")
            continue

        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
        )

        candidates = []
        with torch.no_grad():
            for images, koa_labels, paths in tqdm(loader, desc=f"  [{split}]", leave=False):
                images = images.to(device)
                logits = teacher(images)
                probs  = F.softmax(logits, dim=1)

                max_probs, preds = probs.max(dim=1)

                for i, path in enumerate(paths):
                    p_normal = probs[i, 0].item()
                    p_osteo  = probs[i, 1].item()
                    candidates.append({
                        "path": path,
                        "koa_grade": int(koa_labels[i].item()),
                        "pred": int(preds[i].item()),
                        "confidence": float(max_probs[i].item()),
                        "prob_normal": float(p_normal),
                        "prob_osteo": float(p_osteo),
                    })

        # 1) Strict high-confidence labels.
        split_selected = {}
        for c in candidates:
            if c["confidence"] >= args.threshold:
                split_selected[c["path"]] = {
                    "label": c["pred"],
                    "confidence": round(c["confidence"], 5),
                    "prob_normal": round(c["prob_normal"], 5),
                    "prob_osteo": round(c["prob_osteo"], 5),
                    "koa_grade": c["koa_grade"],
                    "split": split,
                    "source": "high_conf",
                }

        # 2) Optional anti-collapse fill for osteo positives.
        added_ratio_fill = 0
        added_ratio_low_conf = 0
        added_fallback   = 0
        if not args.disable_ratio_fill and len(split_selected) > 0 and args.target_osteo_ratio > 0:
            current_osteo = sum(1 for v in split_selected.values() if v["label"] == 1)
            target_osteo  = max(1, int(round(args.target_osteo_ratio * len(split_selected))))

            if current_osteo < target_osteo:
                need = target_osteo - current_osteo
                extras = [
                    c for c in candidates
                    if c["path"] not in split_selected and c["prob_osteo"] >= args.min_osteo_confidence
                ]
                extras.sort(key=lambda x: x["prob_osteo"], reverse=True)

                for c in extras[:need]:
                    split_selected[c["path"]] = {
                        "label": 1,
                        "confidence": round(c["prob_osteo"], 5),
                        "prob_normal": round(c["prob_normal"], 5),
                        "prob_osteo": round(c["prob_osteo"], 5),
                        "koa_grade": c["koa_grade"],
                        "split": split,
                        "source": "ratio_fill",
                    }
                    added_ratio_fill += 1

                # Optionally continue with lower-confidence positives to avoid total collapse.
                still_need = target_osteo - sum(1 for v in split_selected.values() if v["label"] == 1)
                if still_need > 0 and args.allow_low_conf_ratio_fill:
                    low_conf_extras = [
                        c for c in candidates
                        if c["path"] not in split_selected
                    ]
                    low_conf_extras.sort(key=lambda x: x["prob_osteo"], reverse=True)
                    for c in low_conf_extras[:still_need]:
                        split_selected[c["path"]] = {
                            "label": 1,
                            "confidence": round(c["prob_osteo"], 5),
                            "prob_normal": round(c["prob_normal"], 5),
                            "prob_osteo": round(c["prob_osteo"], 5),
                            "koa_grade": c["koa_grade"],
                            "split": split,
                            "source": "ratio_fill_low_conf",
                        }
                        added_ratio_low_conf += 1

            # If there are still zero osteo labels, force-add the single best osteo candidate.
            if sum(1 for v in split_selected.values() if v["label"] == 1) == 0:
                fallback = [c for c in candidates if c["path"] not in split_selected]
                fallback.sort(key=lambda x: x["prob_osteo"], reverse=True)
                if fallback:
                    c = fallback[0]
                    split_selected[c["path"]] = {
                        "label": 1,
                        "confidence": round(c["prob_osteo"], 5),
                        "prob_normal": round(c["prob_normal"], 5),
                        "prob_osteo": round(c["prob_osteo"], 5),
                        "koa_grade": c["koa_grade"],
                        "split": split,
                        "source": "ratio_fallback",
                    }
                    added_fallback += 1

        all_pseudo.update(split_selected)

        accepted = len(split_selected)
        split_normal = sum(1 for v in split_selected.values() if v["label"] == 0)
        split_osteo = accepted - split_normal
        print(
            f"    Accepted: {accepted:,} / {len(ds):,} ({100*accepted/max(len(ds),1):.1f}%)"
            f" | normal={split_normal:,} osteo={split_osteo:,}"
            f" | ratio_fill={added_ratio_fill:,} low_conf_fill={added_ratio_low_conf:,} fallback={added_fallback:,}"
        )

    # ── Statistics ────────────────────────────────────────────────────────────
    total   = len(all_pseudo)
    normal  = sum(1 for v in all_pseudo.values() if v["label"] == 0)
    osteo   = sum(1 for v in all_pseudo.values() if v["label"] == 1)

    print(f"\n  {'─'*50}")
    print(f"  Total pseudo-labels : {total:,}")
    print(f"  Normal              : {normal:,}  ({100*normal/max(total,1):.1f}%)")
    print(f"  Osteoporosis        : {osteo:,}  ({100*osteo/max(total,1):.1f}%)")

    by_source: dict = defaultdict(int)
    for v in all_pseudo.values():
        by_source[v.get("source", "unknown")] += 1
    print("\n  Sources:")
    for k in sorted(by_source.keys()):
        print(f"    {k:14s}: {by_source[k]:,}")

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

        # Bucketed quality view helps decide whether threshold should be tightened.
        buckets = {
            "0.85-0.90": 0,
            "0.90-0.95": 0,
            "0.95-1.00": 0,
        }
        for c in confs:
            if 0.85 <= c < 0.90:
                buckets["0.85-0.90"] += 1
            elif 0.90 <= c < 0.95:
                buckets["0.90-0.95"] += 1
            elif c >= 0.95:
                buckets["0.95-1.00"] += 1

        print("\n  Confidence buckets:")
        for k, v in buckets.items():
            print(f"    {k:10s}: {v:,}")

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
