"""
src/train_baselines.py — Phase 5: Train single-task baseline models on KOA.

Trains ResNet-50, VGG-19, DenseNet-121, EfficientNet-B3, and EfficientNet-B4 (single-task)
as comparison baselines. Results are saved for the paper comparison table.

Usage:
    python src/train_baselines.py                  # train all baselines
    python src/train_baselines.py --model resnet50 # train one baseline
    python src/train_baselines.py --epochs 30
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

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import KOADataset, get_transforms
from src.evaluate import multiclass_metrics, print_results_table
from src.models import SingleTaskBaseline
from src.utils import (
    EarlyStopping,
    load_checkpoint,
    plot_training_history,
    save_checkpoint,
    save_experiment_config,
    set_all_seeds,
)

# ─────────────────────────────────────────────────────────────────────────────
# Baseline registry
# ─────────────────────────────────────────────────────────────────────────────

BASELINES = [
    {"name": "resnet50",          "backbone": "resnet50",          "num_classes": 5},
    {"name": "vgg19",             "backbone": "vgg19",             "num_classes": 5},
    {"name": "densenet121",       "backbone": "densenet121",       "num_classes": 5},
    {"name": "efficientnet_b3",   "backbone": "efficientnet_b3",   "num_classes": 5},
    {"name": "efficientnet_b4",   "backbone": "efficientnet_b4",   "num_classes": 5},
]


def parse_args(args_list=None):
    p = argparse.ArgumentParser(description="Train single-task KOA baseline models")
    p.add_argument("--model",      type=str,   default="all",
                   choices=["all"] + [b["name"] for b in BASELINES])
    p.add_argument("--epochs",     type=int,   default=Config.EPOCHS)
    p.add_argument("--batch_size", type=int,   default=Config.BATCH_SIZE)
    p.add_argument("--lr",         type=float, default=Config.LEARNING_RATE)
    p.add_argument("--wd",         type=float, default=Config.WEIGHT_DECAY)
    p.add_argument("--patience",   type=int,   default=Config.EARLY_STOPPING_PATIENCE)
    p.add_argument("--seed",       type=int,   default=Config.SEED)
    p.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                   help="Train baselines on data/preprocessed/KOA_kaggle")
    p.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                   help="Train baselines on data/raw/KOA_kaggle")
    p.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
    return p.parse_args(args_list)


# ─────────────────────────────────────────────────────────────────────────────
# Single epoch
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    ctx  = torch.enable_grad() if train else torch.no_grad()
    desc = "[Train]" if train else "[Val  ]"

    with ctx:
        for images, labels, _ in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            logits = model(images)
            loss   = criterion(logits, labels)
            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct    += logits.argmax(1).eq(labels).sum().item()
            n          += images.size(0)

    return total_loss / n, 100.0 * correct / n


# ─────────────────────────────────────────────────────────────────────────────
# Train a single baseline
# ─────────────────────────────────────────────────────────────────────────────

def train_one_baseline(cfg: dict, args, loaders: dict) -> dict:
    device   = Config.DEVICE
    name     = cfg["name"]
    ckpt_dir = Config.CHECKPOINT_DIR / "baselines" / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  ── Training baseline: {name} ──────────────────────────")
    model = SingleTaskBaseline(
        backbone_name=cfg["backbone"],
        num_classes=cfg["num_classes"],
        pretrained=True,
    ).to(device)
    params_m = model.num_parameters() / 1e6
    print(f"     Parameters: {params_m:.2f}M")

    koa_weights = torch.tensor(Config.KOA_CLASS_WEIGHTS, dtype=torch.float32).to(device)
    criterion   = nn.CrossEntropyLoss(weight=koa_weights, label_smoothing=Config.LABEL_SMOOTHING)
    optimizer   = AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler   = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    early_stop  = EarlyStopping(patience=args.patience, mode="max")

    history  = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "lr"]}
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, loaders["val"],   criterion, optimizer, device, train=False)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(vl_acc)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)
        history["lr"].append(lr)

        print(f"     Epoch {epoch:3d}/{args.epochs} │ "
              f"Train={tr_acc:.2f}% │ Val={vl_acc:.2f}% │ LR={lr:.2e}")

        ckpt = {
            "epoch": epoch, "model_state_dict": model.state_dict(),
            "val_acc": vl_acc, "history": history,
            "backbone": cfg["backbone"], "params_m": params_m,
        }
        save_checkpoint(ckpt, ckpt_dir, "latest.pth")
        if vl_acc > best_acc:
            best_acc = vl_acc
            save_checkpoint(ckpt, ckpt_dir, "best.pth")
            print(f"     ✓ Best saved: {vl_acc:.2f}%")
        if epoch % Config.SAVE_EVERY_N_EPOCHS == 0:
            save_checkpoint(ckpt, ckpt_dir, f"epoch_{epoch:03d}.pth")
        if early_stop(vl_acc):
            print(f"     Early stopping at epoch {epoch}")
            break

    # ── Test evaluation ────────────────────────────────────────────────────────
    print(f"     Loading best.pth for test evaluation...")
    load_checkpoint(ckpt_dir / "best.pth", model, device=device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels, _ in tqdm(loaders["test"], desc="     [Test]", leave=False):
            images = images.to(device)
            preds  = model(images).argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    import numpy as np
    test_m = multiclass_metrics(np.array(all_labels), np.array(all_preds))

    print(f"     Test Accuracy={test_m['accuracy']*100:.2f}%  QWK={test_m['qwk']:.4f}  F1={test_m['macro_f1']:.4f}")

    # ── Save history & curves ──────────────────────────────────────────────────
    with open(ckpt_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_training_history(
        history,
        save_path=Config.RESULTS_DIR / "phase2_baselines" / f"{name}_training.png",
        title=f"Baseline: {name}",
    )

    save_experiment_config(
        {"backbone": cfg["backbone"], "epochs": args.epochs, "lr": args.lr},
        test_m,
        Config.RESULTS_DIR / "phase2_baselines" / f"{name}_results.json",
    )

    return {
        "name": name,
        **test_m,
        "params_m": params_m,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def train_baselines(args=None):
    if args is None:
        import sys
        if 'ipykernel' in sys.modules:
            args = parse_args([])
        else:
            args = parse_args()
            
    set_all_seeds(args.seed)

    print("\n" + "=" * 60)
    print("  Phase 5: Baseline Experiments (Single-Task KOA)")
    print("=" * 60)

    koa_root = Config.get_koa_data_dir(use_preprocessed=args.use_preprocessed)
    print(f"  KOA root: {koa_root}")

    # ── Load datasets once (shared across baselines) ──────────────────────────
    print("\nLoading KOA datasets...")
    try:
        loaders = {
            split: DataLoader(
                KOADataset(koa_root, split=split, transform=get_transforms(split)),
                batch_size=args.batch_size,
                shuffle=(split == "train"),
                num_workers=Config.NUM_WORKERS
            )
            for split in ["train", "val", "test"]
        }
    except RuntimeError as e:
        print(f"\n✗ Dataset error: {e}")
        sys.exit(1)

    for split in loaders:
        print(f"  {split:5s}: {len(loaders[split].dataset):,} images")

    # ── Select which baselines to run ─────────────────────────────────────────
    selected = BASELINES if args.model == "all" else [
        b for b in BASELINES if b["name"] == args.model
    ]

    all_results = []
    for cfg in selected:
        result = train_one_baseline(cfg, args, loaders)
        all_results.append(result)

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  BASELINE SUMMARY TABLE")
    print_results_table(all_results)

    # Save combined results
    out = Config.RESULTS_DIR / "phase2_baselines" / "all_baseline_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Combined results saved → {out}\n")

    return all_results


if __name__ == "__main__":
    train_baselines()
