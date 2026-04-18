"""
src/train_teacher.py — Train the binary KOP teacher model.

Phase 3: Train EfficientNet-B0..B4 on combined KOP dataset (Normal / Osteoporosis).
The resulting model is used as the teacher for pseudo-labeling KOA images.

Usage:
    python src/train_teacher.py
    python src/train_teacher.py --epochs 30 --batch_size 4
    python src/train_teacher.py --backbone efficientnet_b2
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

# ── Allow running as a top-level script ──────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import BinaryKOPDataset, get_transforms
from src.models import BinaryKOPTeacher
from src.utils import (
    EarlyStopping,
    plot_training_history,
    save_checkpoint,
    save_experiment_config,
    set_all_seeds,
)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train binary KOP teacher model")
    p.add_argument("--epochs",      type=int,   default=Config.EPOCHS)
    p.add_argument("--batch_size",  type=int,   default=Config.BATCH_SIZE)
    p.add_argument("--lr",          type=float, default=Config.LEARNING_RATE)
    p.add_argument("--wd",          type=float, default=Config.WEIGHT_DECAY)
    p.add_argument("--patience",    type=int,   default=Config.EARLY_STOPPING_PATIENCE)
    p.add_argument("--seed",        type=int,   default=Config.SEED)
    p.add_argument("--backbone",    type=str,   default=Config.TEACHER_BACKBONE,
                   choices=Config.AVAILABLE_EFFICIENTNET_BACKBONES,
                   help="Teacher backbone")
    p.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                   help="Train using data/preprocessed/KOP_binary")
    p.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                   help="Train using data/raw/KOP_binary")
    p.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
    p.add_argument("--no_pretrain", action="store_true", help="Skip ImageNet weights")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    """Run one training or validation epoch. Returns (avg_loss, accuracy)."""
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    desc = "[Train]" if train else "[Val  ]"
    pbar = tqdm(loader, desc=desc, leave=False)

    with ctx:
        for images, labels, _ in pbar:
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            logits = model(images)
            loss   = criterion(logits, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds       = logits.argmax(dim=1)
            correct    += preds.eq(labels).sum().item()
            n          += images.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100*correct/n:.1f}%")

    return total_loss / n, 100.0 * correct / n


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def train_teacher(args=None):
    if args is None:
        args = parse_args()

    args.backbone = getattr(args, "backbone", Config.TEACHER_BACKBONE)

    set_all_seeds(args.seed)
    device = Config.DEVICE
    ckpt_dir = Config.CHECKPOINT_DIR / "teacher"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Phase 3: Binary KOP Teacher Training")
    print("=" * 60)
    print(f"  Device       : {device}")
    print(f"  Backbone     : {args.backbone}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  LR           : {args.lr}")
    print(f"  Preprocessed : {args.use_preprocessed}")
    print(f"  Checkpoints  : {ckpt_dir}\n")

    kop_root = Config.get_kop_data_dir(use_preprocessed=args.use_preprocessed)
    print(f"  KOP root     : {kop_root}")

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("Loading datasets...")
    try:
        train_ds = BinaryKOPDataset(kop_root, split="train", transform=get_transforms("train"))
        val_ds   = BinaryKOPDataset(kop_root, split="val",   transform=get_transforms("val"))
    except RuntimeError as e:
        print(f"\n✗ Dataset error: {e}")
        print("  Make sure data is placed at:")
        print(f"    {kop_root}/train/normal/ and {kop_root}/train/osteoporosis/")
        sys.exit(1)

    print(f"  Train : {len(train_ds):,} images  {train_ds.class_counts()}")
    print(f"  Val   : {len(val_ds):,}   images  {val_ds.class_counts()}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=Config.NUM_WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=Config.NUM_WORKERS)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = BinaryKOPTeacher(
        pretrained=not args.no_pretrain,
        backbone_name=args.backbone,
    ).to(device)
    print(f"\n  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── Loss / optimizer / scheduler ──────────────────────────────────────────
    kop_weights = torch.tensor(Config.KOP_CLASS_WEIGHTS, dtype=torch.float32).to(device)
    criterion   = nn.CrossEntropyLoss(weight=kop_weights)
    optimizer   = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler   = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    early_stop  = EarlyStopping(patience=args.patience, mode="max")

    # ── History ───────────────────────────────────────────────────────────────
    history  = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "lr"]}
    best_acc = 0.0

    print("\n  Starting training...\n")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_acc)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        print(f"  Epoch {epoch:3d}/{args.epochs} │ "
              f"Train loss={train_loss:.4f} acc={train_acc:.2f}% │ "
              f"Val loss={val_loss:.4f} acc={val_acc:.2f}% │ "
              f"LR={current_lr:.2e}")

        # ── Checkpointing ─────────────────────────────────────────────────────
        ckpt = {
            "epoch"             : epoch,
            "model_state_dict"  : model.state_dict(),
            "optimizer_state_dict" : optimizer.state_dict(),
            "scheduler_state_dict" : scheduler.state_dict(),
            "val_acc"           : val_acc,
            "backbone"          : args.backbone,
            "history"           : history,
        }
        save_checkpoint(ckpt, ckpt_dir, "latest.pth")

        if val_acc > best_acc:
            best_acc = val_acc
            save_checkpoint(ckpt, ckpt_dir, "best.pth")
            print(f"    ✓ Best model saved! Val acc: {val_acc:.2f}%")

        if epoch % Config.SAVE_EVERY_N_EPOCHS == 0:
            save_checkpoint(ckpt, ckpt_dir, f"epoch_{epoch:03d}.pth")

        # ── Early stopping ────────────────────────────────────────────────────
        if early_stop(val_acc):
            print(f"\n  Early stopping at epoch {epoch} (patience={args.patience})")
            break

    # ── Save history ──────────────────────────────────────────────────────────
    with open(ckpt_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # ── Save experiment log ───────────────────────────────────────────────────
    save_experiment_config(
        config_dict=vars(args),
        results={"best_val_acc": best_acc, "final_epoch": epoch},
        save_path=Config.RESULTS_DIR / "phase1_teacher" / "experiment_log.json",
    )

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_training_history(
        history,
        save_path=Config.RESULTS_DIR / "phase1_teacher" / "training_curves.png",
        title="Binary KOP Teacher — Training History",
    )

    print(f"\n{'='*60}")
    print(f"  ✓ Teacher training complete!")
    print(f"  Best Val Accuracy : {best_acc:.2f}%")
    print(f"  Checkpoint         : {ckpt_dir / 'best.pth'}")
    print(f"{'='*60}\n")

    return model, history


if __name__ == "__main__":
    train_teacher()
