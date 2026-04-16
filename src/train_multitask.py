"""
src/train_multitask.py — Phase 6: Train the multi-task knee model.

Trains EfficientNet-B3 + CBAM with dual heads (binary KOP + 5-class KOA)
using the DualLabelDataset built from KOA images + pseudo-labels.

Usage:
    python src/train_multitask.py
    python src/train_multitask.py --epochs 40 --alpha 0.3 --beta 0.7
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import DualLabelDataset, get_transforms
from src.evaluate import multiclass_metrics, binary_metrics, print_metrics
from src.models import MultiTaskKneeModel, MultiTaskLoss
from src.utils import (
    EarlyStopping,
    load_checkpoint,
    plot_training_history,
    save_checkpoint,
    save_experiment_config,
    set_all_seeds,
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args(args_list=None):
    p = argparse.ArgumentParser(description="Train multi-task knee model")
    p.add_argument("--epochs",     type=int,   default=Config.EPOCHS)
    p.add_argument("--batch_size", type=int,   default=Config.BATCH_SIZE)
    p.add_argument("--lr",         type=float, default=Config.LEARNING_RATE)
    p.add_argument("--wd",         type=float, default=Config.WEIGHT_DECAY)
    p.add_argument("--alpha",      type=float, default=Config.ALPHA,
                   help="KOP loss weight")
    p.add_argument("--beta",       type=float, default=Config.BETA,
                   help="KOA loss weight")
    p.add_argument("--patience",   type=int,   default=Config.EARLY_STOPPING_PATIENCE)
    p.add_argument("--seed",       type=int,   default=Config.SEED)
    p.add_argument("--resume",     type=str,   default=None,
                   help="Path to checkpoint to resume from")
    return p.parse_args(args_list)


# ─────────────────────────────────────────────────────────────────────────────
# Epoch runner
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    """
    Run one epoch. Returns per-task losses and collected predictions.
    """
    model.train() if train else model.eval()
    ctx  = torch.enable_grad() if train else torch.no_grad()
    desc = "[Train]" if train else "[Val  ]"

    totals = {"loss": 0, "kop_loss": 0, "koa_loss": 0, "n": 0}
    kop_preds_all, kop_labels_all = [], []
    koa_preds_all, koa_labels_all = [], []

    with ctx:
        pbar = tqdm(loader, desc=desc, leave=False)
        for batch in pbar:
            images     = batch["image"].to(device)
            kop_labels = batch["kop_label"].to(device)
            koa_labels = batch["koa_label"].to(device)
            bs         = images.size(0)

            if train:
                optimizer.zero_grad()

            kop_logits, koa_logits = model(images)
            total_loss, kop_loss, koa_loss = criterion(
                kop_logits, koa_logits, kop_labels, koa_labels
            )

            if train:
                total_loss.backward()
                optimizer.step()

            totals["loss"]     += total_loss.item() * bs
            totals["kop_loss"] += kop_loss.item()   * bs
            totals["koa_loss"] += koa_loss.item()   * bs
            totals["n"]        += bs

            kop_preds_all.extend(kop_logits.argmax(1).cpu().numpy())
            kop_labels_all.extend(kop_labels.cpu().numpy())
            koa_preds_all.extend(koa_logits.argmax(1).cpu().numpy())
            koa_labels_all.extend(koa_labels.cpu().numpy())

            kop_acc = 100 * np.mean(np.array(kop_preds_all) == np.array(kop_labels_all))
            koa_acc = 100 * np.mean(np.array(koa_preds_all) == np.array(koa_labels_all))
            pbar.set_postfix(
                loss=f"{total_loss.item():.3f}",
                kop=f"{kop_acc:.1f}%",
                koa=f"{koa_acc:.1f}%",
            )

    n = totals["n"]
    return {
        "loss"     : totals["loss"]     / n,
        "kop_loss" : totals["kop_loss"] / n,
        "koa_loss" : totals["koa_loss"] / n,
        "kop_preds": np.array(kop_preds_all),
        "kop_labels": np.array(kop_labels_all),
        "koa_preds": np.array(koa_preds_all),
        "koa_labels": np.array(koa_labels_all),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def train_multitask(args=None):
    if args is None:
        import sys
        if 'ipykernel' in sys.modules:
            args = parse_args([])
        else:
            args = parse_args()
    set_all_seeds(args.seed)
    device   = Config.DEVICE
    ckpt_dir = Config.CHECKPOINT_DIR / "multitask"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Phase 6: Multi-Task Model Training")
    print("=" * 60)
    print(f"  Device      : {device}")
    print(f"  Backbone    : {Config.BACKBONE} + CBAM")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Batch size  : {args.batch_size}")
    print(f"  Loss alpha  : {args.alpha} (KOP)  beta: {args.beta} (KOA)")
    print(f"  Checkpoint  : {ckpt_dir}\n")

    # ── Verify pseudo-label file ───────────────────────────────────────────────
    if not Config.PSEUDO_LABELS_PATH.exists():
        print(f"✗ Pseudo-labels not found: {Config.PSEUDO_LABELS_PATH}")
        print("  Run: python src/pseudo_label.py  first.")
        sys.exit(1)

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("Loading dual-label datasets...")
    try:
        loaders = {}
        for split in ["train", "val", "test"]:
            ds = DualLabelDataset(
                koa_root=Config.KOA_RAW,
                pseudo_labels_path=Config.PSEUDO_LABELS_PATH,
                split=split,
                transform=get_transforms(split),
            )
            loaders[split] = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=(split == "train"),
                num_workers=Config.NUM_WORKERS
            )
            print(f"  {split:5s}: {len(ds):,} dual-labeled samples")
    except (RuntimeError, FileNotFoundError) as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)

    # ── Model ─────────────────────────────────────────────────────────────────
    model    = MultiTaskKneeModel(backbone_name=Config.BACKBONE, pretrained=True).to(device)
    criterion = MultiTaskLoss(alpha=args.alpha, beta=args.beta, device=device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    early_stop = EarlyStopping(patience=args.patience, mode="max")

    print(f"\n  Model parameters: {model.num_parameters():,}")

    # ── Resume if requested ───────────────────────────────────────────────────
    start_epoch  = 1
    best_koa_qwk = 0.0
    history = {k: [] for k in [
        "train_total_loss", "train_kop_loss", "train_koa_loss",
        "train_kop_acc",    "train_koa_acc",
        "val_total_loss",   "val_kop_loss",   "val_koa_loss",
        "val_kop_acc",      "val_koa_acc",    "val_koa_qwk",   "lr",
    ]}

    if args.resume:
        resume_path = Path(args.resume)
        if resume_path.exists():
            ckpt = load_checkpoint(resume_path, model, optimizer, device=device)
            start_epoch  = ckpt.get("epoch", 0) + 1
            best_koa_qwk = ckpt.get("val_koa_qwk", 0.0)
            if "history" in ckpt:
                history = ckpt["history"]
            print(f"\n  Resumed from epoch {start_epoch-1} | Best QWK={best_koa_qwk:.4f}")
        else:
            print(f"  ⚠ Resume path not found: {resume_path} — starting fresh")

    # ── Training loop ─────────────────────────────────────────────────────────
    print("\n  Starting training...\n")

    from src.evaluate import quadratic_weighted_kappa

    for epoch in range(start_epoch, args.epochs + 1):
        # Train
        tr = run_epoch(model, loaders["train"], criterion, optimizer, device, train=True)
        # Val
        vl = run_epoch(model, loaders["val"],   criterion, optimizer, device, train=False)

        tr_kop_acc = float(100 * np.mean(tr["kop_preds"] == tr["kop_labels"]))
        tr_koa_acc = float(100 * np.mean(tr["koa_preds"] == tr["koa_labels"]))
        vl_kop_acc = float(100 * np.mean(vl["kop_preds"] == vl["kop_labels"]))
        vl_koa_acc = float(100 * np.mean(vl["koa_preds"] == vl["koa_labels"]))
        vl_koa_qwk = float(quadratic_weighted_kappa(vl["koa_labels"], vl["koa_preds"]))

        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(vl_koa_qwk)

        for k, v in [
            ("train_total_loss", tr["loss"]),   ("train_kop_loss", tr["kop_loss"]),
            ("train_koa_loss",   tr["koa_loss"]),("train_kop_acc",  tr_kop_acc),
            ("train_koa_acc",    tr_koa_acc),   ("val_total_loss",  vl["loss"]),
            ("val_kop_loss",     vl["kop_loss"]),("val_koa_loss",   vl["koa_loss"]),
            ("val_kop_acc",      vl_kop_acc),   ("val_koa_acc",     vl_koa_acc),
            ("val_koa_qwk",      vl_koa_qwk),   ("lr",              lr),
        ]:
            history[k].append(v)

        print(f"  Epoch {epoch:3d}/{args.epochs} │ "
              f"Loss={tr['loss']:.4f} │ "
              f"KOP  Train={tr_kop_acc:.1f}% Val={vl_kop_acc:.1f}% │ "
              f"KOA  Train={tr_koa_acc:.1f}% Val={vl_koa_acc:.1f}% │ "
              f"QWK={vl_koa_qwk:.4f} │ LR={lr:.2e}")

        ckpt = {
            "epoch"             : epoch,
            "model_state_dict"  : model.state_dict(),
            "optimizer_state_dict" : optimizer.state_dict(),
            "scheduler_state_dict" : scheduler.state_dict(),
            "val_koa_qwk"       : vl_koa_qwk,
            "val_kop_acc"       : vl_kop_acc,
            "val_koa_acc"       : vl_koa_acc,
            "history"           : history,
        }
        save_checkpoint(ckpt, ckpt_dir, "latest.pth")
        if vl_koa_qwk > best_koa_qwk:
            best_koa_qwk = vl_koa_qwk
            save_checkpoint(ckpt, ckpt_dir, "best.pth")
            print(f"    ✓ Best model saved! KOA QWK: {vl_koa_qwk:.4f}")
        if epoch % Config.SAVE_EVERY_N_EPOCHS == 0:
            save_checkpoint(ckpt, ckpt_dir, f"epoch_{epoch:03d}.pth")
        if early_stop(vl_koa_qwk):
            print(f"\n  Early stopping at epoch {epoch}")
            break

    # ── Final test evaluation ─────────────────────────────────────────────────
    print("\n  Running final test evaluation...")
    load_checkpoint(ckpt_dir / "best.pth", model, device=device)

    ts = run_epoch(model, loaders["test"], criterion, optimizer, device, train=False)
    kop_m = binary_metrics(ts["kop_labels"], ts["kop_preds"])
    koa_m = multiclass_metrics(ts["koa_labels"], ts["koa_preds"])
    print_metrics(kop_m)
    print_metrics(koa_m)

    # ── Save everything ────────────────────────────────────────────────────────
    with open(ckpt_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_training_history(
        history,
        save_path=Config.RESULTS_DIR / "phase3_multitask" / "training_curves.png",
        title="Multi-Task Model — Training History",
    )
    save_experiment_config(
        config_dict={"alpha": args.alpha, "beta": args.beta, "epochs": args.epochs},
        results={"kop": kop_m, "koa": koa_m},
        save_path=Config.RESULTS_DIR / "phase3_multitask" / "experiment_log.json",
    )

    print(f"\n{'='*60}")
    print(f"  ✓ Multi-task training complete!")
    print(f"  Best Val KOA QWK : {best_koa_qwk:.4f}")
    print(f"  Checkpoint        : {ckpt_dir / 'best.pth'}")
    print(f"{'='*60}\n")

    return model, history


if __name__ == "__main__":
    train_multitask()
