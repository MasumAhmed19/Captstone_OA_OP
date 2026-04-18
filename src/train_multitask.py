"""
src/train_multitask.py — Phase 6: Train the multi-task knee model.

Trains EfficientNet-B0..B4 + CBAM with dual heads (binary KOP + 5-class KOA)
using the DualLabelDataset built from KOA images + pseudo-labels.

Usage:
    python src/train_multitask.py
    python src/train_multitask.py --epochs 40 --alpha 0.3 --beta 0.7
    python src/train_multitask.py --backbone efficientnet_b2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler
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
    p.add_argument("--backbone",   type=str,   default=Config.BACKBONE,
                   choices=Config.AVAILABLE_EFFICIENTNET_BACKBONES,
                   help="Backbone for multitask model")
    p.add_argument("--dropout",    type=float, default=Config.DROPOUT,
                   help="Dropout used in shared and task heads")
    p.add_argument("--freeze_backbone_epochs", type=int, default=2,
                   help="Number of initial epochs to freeze backbone for transfer learning")
    p.add_argument("--backbone_lr_scale", type=float, default=0.2,
                   help="Backbone LR multiplier relative to --lr after unfreezing")
    p.add_argument("--kop_loss_mode", type=str, default="confidence_weighted_ce",
                   choices=["ce", "confidence_weighted_ce"],
                   help="KOP loss strategy for pseudo labels")
    p.add_argument("--kop_loss_type", type=str, default=Config.MULTITASK_KOP_LOSS_TYPE,
                   choices=["ce", "focal"],
                   help="KOP base criterion (plain CE or focal)")
    p.add_argument("--focal_alpha", type=float, default=Config.KOP_FOCAL_ALPHA,
                   help="Focal loss alpha for KOP loss type=focal")
    p.add_argument("--focal_gamma", type=float, default=Config.KOP_FOCAL_GAMMA,
                   help="Focal loss gamma for KOP loss type=focal")
    p.add_argument("--kop_confidence_power", type=float, default=Config.MULTITASK_KOP_CONFIDENCE_POWER,
                   help="Exponent for pseudo-label confidence weighting")
    p.add_argument("--kop_positive_boost", type=float, default=Config.MULTITASK_KOP_POSITIVE_BOOST,
                   help="Extra multiplier for pseudo-positive samples in KOP loss")
    p.add_argument("--min_kop_positive_rate_warn", type=float, default=0.05,
                   help="Warn if observed pseudo-positive rate drops below this")
    p.add_argument("--use_weighted_sampler", dest="use_weighted_sampler", action="store_true",
                   help="Use class-balanced sampling by pseudo KOP label for training split")
    p.add_argument("--no_weighted_sampler", dest="use_weighted_sampler", action="store_false",
                   help="Disable weighted sampler")
    p.set_defaults(use_weighted_sampler=Config.MULTITASK_USE_WEIGHTED_SAMPLER)
    p.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                   help="Use data/preprocessed/KOA_kaggle for dual-label datasets")
    p.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                   help="Use data/raw/KOA_kaggle for dual-label datasets")
    p.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
    return p.parse_args(args_list)


def set_backbone_trainable(model: MultiTaskKneeModel, trainable: bool) -> None:
    """Freeze/unfreeze backbone parameters for staged transfer learning."""
    for p in model.backbone.parameters():
        p.requires_grad = trainable


def build_optimizer(
    model: MultiTaskKneeModel,
    head_lr: float,
    weight_decay: float,
    backbone_lr_scale: float,
):
    """Use differential learning rates for backbone and heads."""
    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone_params.append(p)
        else:
            head_params.append(p)

    param_groups = []
    if head_params:
        param_groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
    if backbone_params:
        param_groups.append({
            "params": backbone_params,
            "lr": head_lr * backbone_lr_scale,
            "weight_decay": weight_decay,
        })

    return AdamW(param_groups)


# ─────────────────────────────────────────────────────────────────────────────
# Epoch runner
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    train=True,
    kop_loss_mode: str = "ce",
    kop_confidence_power: float = 1.0,
    kop_positive_boost: float = 1.0,
):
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
            kop_conf    = batch.get("kop_confidence", None)
            if kop_conf is not None:
                kop_conf = kop_conf.to(device)
            bs         = images.size(0)

            if train:
                optimizer.zero_grad()

            kop_logits, koa_logits = model(images)
            kop_sample_weights = None
            if kop_loss_mode == "confidence_weighted_ce" and kop_conf is not None:
                # Emphasize reliable pseudo labels and prevent minority collapse.
                kop_sample_weights = torch.clamp(kop_conf, min=1e-3) ** kop_confidence_power
                kop_sample_weights = kop_sample_weights * torch.where(
                    kop_labels == 1,
                    torch.full_like(kop_sample_weights, kop_positive_boost),
                    torch.ones_like(kop_sample_weights),
                )

            total_loss, kop_loss, koa_loss = criterion(
                kop_logits,
                koa_logits,
                kop_labels,
                koa_labels,
                kop_sample_weights=kop_sample_weights,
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
        "kop_pred_pos_rate": float(np.mean(np.array(kop_preds_all) == 1)) if n > 0 else 0.0,
        "kop_label_pos_rate": float(np.mean(np.array(kop_labels_all) == 1)) if n > 0 else 0.0,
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

    # Backward-compatible defaults for notebook/pipeline Namespace objects.
    args.dropout = getattr(args, "dropout", Config.DROPOUT)
    args.backbone = getattr(args, "backbone", Config.BACKBONE)
    args.freeze_backbone_epochs = getattr(args, "freeze_backbone_epochs", 2)
    args.backbone_lr_scale = getattr(args, "backbone_lr_scale", 0.2)
    args.kop_loss_mode = getattr(args, "kop_loss_mode", "confidence_weighted_ce")
    args.kop_loss_type = getattr(args, "kop_loss_type", Config.MULTITASK_KOP_LOSS_TYPE)
    args.focal_alpha = getattr(args, "focal_alpha", Config.KOP_FOCAL_ALPHA)
    args.focal_gamma = getattr(args, "focal_gamma", Config.KOP_FOCAL_GAMMA)
    args.kop_confidence_power = getattr(args, "kop_confidence_power", Config.MULTITASK_KOP_CONFIDENCE_POWER)
    args.kop_positive_boost = getattr(args, "kop_positive_boost", Config.MULTITASK_KOP_POSITIVE_BOOST)
    args.min_kop_positive_rate_warn = getattr(args, "min_kop_positive_rate_warn", 0.05)
    args.use_weighted_sampler = getattr(args, "use_weighted_sampler", Config.MULTITASK_USE_WEIGHTED_SAMPLER)
    args.use_preprocessed = getattr(args, "use_preprocessed", Config.USE_PREPROCESSED_DATA)

    set_all_seeds(args.seed)
    device   = Config.DEVICE
    ckpt_dir = Config.CHECKPOINT_DIR / "multitask"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  Phase 6: Multi-Task Model Training")
    print("=" * 60)
    print(f"  Device      : {device}")
    print(f"  Backbone    : {args.backbone} + CBAM")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Batch size  : {args.batch_size}")
    print(f"  Loss alpha  : {args.alpha} (KOP)  beta: {args.beta} (KOA)")
    print(f"  Dropout     : {args.dropout}")
    print(
        f"  Transfer    : freeze_backbone_epochs={args.freeze_backbone_epochs}, "
        f"backbone_lr_scale={args.backbone_lr_scale}"
    )
    print(
        f"  KOP loss    : type={args.kop_loss_type}, mode={args.kop_loss_mode} "
        f"(conf_power={args.kop_confidence_power}, +pos={args.kop_positive_boost}x, "
        f"focal_alpha={args.focal_alpha}, focal_gamma={args.focal_gamma})"
    )
    print(f"  Preprocessed: {args.use_preprocessed}")
    print(f"  Sampler     : {'weighted' if args.use_weighted_sampler else 'plain shuffle'}")
    print(f"  Checkpoint  : {ckpt_dir}\n")

    koa_root = Config.get_koa_data_dir(use_preprocessed=args.use_preprocessed)
    print(f"  KOA root    : {koa_root}")

    # ── Verify pseudo-label file ───────────────────────────────────────────────
    if not Config.PSEUDO_LABELS_PATH.exists():
        print(f"✗ Pseudo-labels not found: {Config.PSEUDO_LABELS_PATH}")
        print("  Run: python src/pseudo_label.py  first.")
        sys.exit(1)

    # ── Datasets ──────────────────────────────────────────────────────────────
    print("Loading dual-label datasets...")
    pseudo_kop_class_weights = list(Config.KOP_CLASS_WEIGHTS)
    try:
        loaders = {}
        train_ds = None
        for split in ["train", "val", "test"]:
            ds = DualLabelDataset(
                koa_root=koa_root,
                pseudo_labels_path=Config.PSEUDO_LABELS_PATH,
                split=split,
                transform=get_transforms(split),
            )

            if split == "train":
                train_ds = ds

            if split == "train" and args.use_weighted_sampler:
                kop_labels = np.array(ds.get_kop_labels(), dtype=np.int64)
                raw_counts = np.bincount(kop_labels, minlength=Config.KOP_CLASSES).astype(np.float64)
                imbalance_ratio = raw_counts.max() / max(raw_counts.min(), 1.0)
                if imbalance_ratio > 2.0:
                    counts = np.where(raw_counts == 0, 1.0, raw_counts)
                    cls_w = 1.0 / counts
                    sample_w = cls_w[kop_labels]
                    sampler = WeightedRandomSampler(
                        weights=torch.as_tensor(sample_w, dtype=torch.double),
                        num_samples=len(sample_w),
                        replacement=True,
                    )
                    loaders[split] = DataLoader(
                        ds,
                        batch_size=args.batch_size,
                        sampler=sampler,
                        shuffle=False,
                        num_workers=Config.NUM_WORKERS,
                    )
                    print(
                        "  ⚠ Severe pseudo-KOP imbalance detected on train split "
                        f"({imbalance_ratio:.2f}:1). WeightedRandomSampler enabled."
                    )
                else:
                    loaders[split] = DataLoader(
                        ds,
                        batch_size=args.batch_size,
                        shuffle=True,
                        num_workers=Config.NUM_WORKERS,
                    )
                    print(
                        "  Pseudo-KOP imbalance below 2:1 on train split "
                        f"({imbalance_ratio:.2f}:1). Using shuffle instead of sampler."
                    )
            else:
                loaders[split] = DataLoader(
                    ds,
                    batch_size=args.batch_size,
                    shuffle=(split == "train"),
                    num_workers=Config.NUM_WORKERS,
                )
            print(f"  {split:5s}: {len(ds):,} dual-labeled samples")

        if train_ds is not None:
            train_kop = np.array(train_ds.get_kop_labels(), dtype=np.int64)
            train_sources = train_ds.get_sources()
            tr_pos_rate = float(np.mean(train_kop == 1)) if len(train_kop) else 0.0
            tr_pos = int((train_kop == 1).sum())
            tr_neg = int((train_kop == 0).sum())
            print(f"\n  Train pseudo KOP distribution: normal={tr_neg:,} osteo={tr_pos:,} (pos_rate={100*tr_pos_rate:.2f}%)")
            if tr_pos > 0:
                print(f"  Train pseudo ratio            : {tr_neg / max(tr_pos, 1):.2f}:1 (normal:osteo)")

            # Derive robust class weights from pseudo-label frequency.
            counts = np.bincount(train_kop, minlength=Config.KOP_CLASSES).astype(np.float64)
            counts = np.where(counts == 0, 1.0, counts)
            raw_cls_w = counts.sum() / (len(counts) * counts)
            raw_cls_w = np.clip(raw_cls_w, 1.0, 12.0)
            pseudo_kop_class_weights = raw_cls_w.tolist()
            print(
                "  Pseudo-derived KOP class weights: "
                f"normal={pseudo_kop_class_weights[0]:.2f}, osteo={pseudo_kop_class_weights[1]:.2f}"
            )

            source_counts = {}
            for s in train_sources:
                source_counts[s] = source_counts.get(s, 0) + 1
            print("  Train pseudo-label sources:")
            for k in sorted(source_counts.keys()):
                print(f"    {k:18s}: {source_counts[k]:,}")

            if tr_pos_rate < args.min_kop_positive_rate_warn:
                print("  ⚠ Very low pseudo-positive rate. Consider re-running pseudo labeling with ratio fill.")
    except (RuntimeError, FileNotFoundError) as e:
        print(f"\n✗ Error: {e}")
        sys.exit(1)

    # ── Model ─────────────────────────────────────────────────────────────────
    model    = MultiTaskKneeModel(
        backbone_name=args.backbone,
        pretrained=True,
        dropout=args.dropout,
    ).to(device)
    set_backbone_trainable(model, trainable=(args.freeze_backbone_epochs <= 0))
    criterion = MultiTaskLoss(
        alpha=args.alpha,
        beta=args.beta,
        device=device,
        kop_class_weights=pseudo_kop_class_weights,
        kop_loss_type=args.kop_loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
    )
    optimizer = build_optimizer(
        model,
        head_lr=args.lr,
        weight_decay=args.wd,
        backbone_lr_scale=args.backbone_lr_scale,
    )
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
        if args.freeze_backbone_epochs > 0 and epoch == args.freeze_backbone_epochs + 1:
            set_backbone_trainable(model, trainable=True)
            optimizer = build_optimizer(
                model,
                head_lr=args.lr,
                weight_decay=args.wd,
                backbone_lr_scale=args.backbone_lr_scale,
            )
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
            print("  ↻ Backbone unfrozen; switched to differential LR fine-tuning")

        # Train
        tr = run_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device,
            train=True,
            kop_loss_mode=args.kop_loss_mode,
            kop_confidence_power=args.kop_confidence_power,
            kop_positive_boost=args.kop_positive_boost,
        )
        # Val
        vl = run_epoch(
            model,
            loaders["val"],
            criterion,
            optimizer,
            device,
            train=False,
            kop_loss_mode=args.kop_loss_mode,
            kop_confidence_power=args.kop_confidence_power,
            kop_positive_boost=args.kop_positive_boost,
        )

        tr_kop_acc = float(100 * np.mean(tr["kop_preds"] == tr["kop_labels"]))
        tr_koa_acc = float(100 * np.mean(tr["koa_preds"] == tr["koa_labels"]))
        vl_kop_acc = float(100 * np.mean(vl["kop_preds"] == vl["kop_labels"]))
        vl_koa_acc = float(100 * np.mean(vl["koa_preds"] == vl["koa_labels"]))
        vl_koa_qwk = float(quadratic_weighted_kappa(vl["koa_labels"], vl["koa_preds"]))

        lr = max(g["lr"] for g in optimizer.param_groups)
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
        print(
            f"                 KOP+ rate(label/pred): "
            f"train={100*tr['kop_label_pos_rate']:.2f}%/{100*tr['kop_pred_pos_rate']:.2f}%  "
            f"val={100*vl['kop_label_pos_rate']:.2f}%/{100*vl['kop_pred_pos_rate']:.2f}%"
        )

        ckpt = {
            "epoch"             : epoch,
            "model_state_dict"  : model.state_dict(),
            "optimizer_state_dict" : optimizer.state_dict(),
            "scheduler_state_dict" : scheduler.state_dict(),
            "val_koa_qwk"       : vl_koa_qwk,
            "val_kop_acc"       : vl_kop_acc,
            "val_koa_acc"       : vl_koa_acc,
            "backbone"          : args.backbone,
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

    ts = run_epoch(
        model,
        loaders["test"],
        criterion,
        optimizer,
        device,
        train=False,
        kop_loss_mode=args.kop_loss_mode,
        kop_confidence_power=args.kop_confidence_power,
        kop_positive_boost=args.kop_positive_boost,
    )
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
        config_dict={
            "alpha": args.alpha,
            "beta": args.beta,
            "epochs": args.epochs,
            "kop_loss_mode": args.kop_loss_mode,
            "kop_loss_type": args.kop_loss_type,
            "focal_alpha": args.focal_alpha,
            "focal_gamma": args.focal_gamma,
            "kop_confidence_power": args.kop_confidence_power,
            "kop_positive_boost": args.kop_positive_boost,
            "use_weighted_sampler": args.use_weighted_sampler,
            "use_preprocessed": args.use_preprocessed,
            "dropout": args.dropout,
            "backbone": args.backbone,
            "freeze_backbone_epochs": args.freeze_backbone_epochs,
            "backbone_lr_scale": args.backbone_lr_scale,
        },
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
