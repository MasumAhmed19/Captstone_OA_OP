"""
src/ablation.py — Phase 8: Systematic ablation study.

Trains 4 model configurations to isolate the contribution of each component:
    1. Baseline      — EfficientNet-B3/B4, single-task KOA only
    2. + CBAM        — EfficientNet-B3/B4 + CBAM, single-task KOA only
    3. + Multi-task  — EfficientNet-B3/B4, dual heads (no CBAM)
    4. Full model    — EfficientNet-B3/B4 + CBAM, dual heads (our model)

Usage:
    python src/ablation.py
    python src/ablation.py --backbone efficientnet_b4
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import timm
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import DualLabelDataset, KOADataset, get_transforms
from src.evaluate import multiclass_metrics, print_results_table, quadratic_weighted_kappa
from src.models import CBAM, MultiTaskLoss
from src.utils import (
    EarlyStopping,
    save_checkpoint,
    set_all_seeds,
)


# ─────────────────────────────────────────────────────────────────────────────
# Ablation model variants
# ─────────────────────────────────────────────────────────────────────────────

class AblationBaseline(nn.Module):
    """Config 1: EfficientNet-B3/B4, single-task KOA."""
    def __init__(self, backbone_name: str = Config.BACKBONE):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        self.head     = nn.Sequential(
            nn.Dropout(Config.DROPOUT),
            nn.Linear(self.backbone.num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, Config.KOA_CLASSES),
        )
    def forward(self, x):
        return self.head(self.backbone(x))


class AblationWithCBAM(nn.Module):
    """Config 2: EfficientNet-B3/B4 + CBAM, single-task KOA."""
    def __init__(self, backbone_name: str = Config.BACKBONE):
        super().__init__()
        self.backbone  = timm.create_model(
            backbone_name, pretrained=True, features_only=True, out_indices=[4]
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            c = self.backbone(dummy)[0].shape[1]
        self.cbam      = CBAM(c)
        self.pool      = nn.AdaptiveAvgPool2d(1)
        self.head      = nn.Sequential(
            nn.Linear(c, 512), nn.ReLU(), nn.Dropout(Config.DROPOUT),
            nn.Linear(512, Config.KOA_CLASSES),
        )
    def forward(self, x):
        f = self.pool(self.cbam(self.backbone(x)[0]))
        return self.head(f.view(f.size(0), -1))


class AblationMultiTaskNoCBAM(nn.Module):
    """Config 3: EfficientNet-B3/B4, dual heads, NO CBAM."""
    def __init__(self, backbone_name: str = Config.BACKBONE):
        super().__init__()
        self.backbone  = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        fd = self.backbone.num_features
        self.shared    = nn.Sequential(
            nn.Linear(fd, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(Config.DROPOUT)
        )
        self.kop_head  = nn.Linear(512, Config.KOP_CLASSES)
        self.koa_head  = nn.Linear(512, Config.KOA_CLASSES)
    def forward(self, x):
        s = self.shared(self.backbone(x))
        return self.kop_head(s), self.koa_head(s)


# Config 4 is the full MultiTaskKneeModel — imported below
from src.models import MultiTaskKneeModel as AblationFull


ABLATION_CONFIGS = [
    {
        "id"          : 1,
        "name"        : "Baseline (EfficientNet, KOA only)",
        "model_class" : AblationBaseline,
        "multitask"   : False,
        "use_cbam"    : False,
    },
    {
        "id"          : 2,
        "name"        : "+ CBAM (EfficientNet + CBAM, KOA only)",
        "model_class" : AblationWithCBAM,
        "multitask"   : False,
        "use_cbam"    : True,
    },
    {
        "id"          : 3,
        "name"        : "+ Multi-task (no CBAM)",
        "model_class" : AblationMultiTaskNoCBAM,
        "multitask"   : True,
        "use_cbam"    : False,
    },
    {
        "id"          : 4,
        "name"        : "Full model (+ CBAM + Multi-task)",
        "model_class" : AblationFull,
        "multitask"   : True,
        "use_cbam"    : True,
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────────────────────────

EPOCHS    = 20          # Shorter for ablation; change if you want full runs
BATCH     = Config.BATCH_SIZE
DEVICE    = Config.DEVICE


def _train_single_task_epoch(model, loader, criterion, optimizer, train=True):
    model.train() if train else model.eval()
    ctx = torch.enable_grad() if train else torch.no_grad()
    preds_all, labels_all = [], []
    with ctx:
        for images, labels, _ in tqdm(loader, leave=False, desc="[train]" if train else "[val]"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            if train:
                optimizer.zero_grad()
            out  = model(images)
            loss = criterion(out, labels)
            if train:
                loss.backward(); optimizer.step()
            preds_all.extend(out.argmax(1).cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
    return np.mean(np.array(preds_all) == np.array(labels_all)) * 100, preds_all, labels_all


def _train_multi_task_epoch(model, loader, criterion, optimizer, train=True):
    model.train() if train else model.eval()
    ctx = torch.enable_grad() if train else torch.no_grad()
    koa_preds_all, koa_labels_all = [], []
    with ctx:
        for batch in tqdm(loader, leave=False, desc="[train]" if train else "[val]"):
            images     = batch["image"].to(DEVICE)
            kop_labels = batch["kop_label"].to(DEVICE)
            koa_labels = batch["koa_label"].to(DEVICE)
            if train:
                optimizer.zero_grad()
            kop_out, koa_out = model(images)
            total_loss, _, _ = criterion(kop_out, koa_out, kop_labels, koa_labels)
            if train:
                total_loss.backward(); optimizer.step()
            koa_preds_all.extend(koa_out.argmax(1).cpu().numpy())
            koa_labels_all.extend(koa_labels.cpu().numpy())
    acc = np.mean(np.array(koa_preds_all) == np.array(koa_labels_all)) * 100
    return acc, koa_preds_all, koa_labels_all


def _run_ablation_config(cfg: dict, loaders_single: dict, loaders_dual: dict, backbone_name: str) -> dict:
    label     = cfg["name"]
    multitask = cfg["multitask"]

    print(f"\n  ── Ablation Config {cfg['id']}: {label}")
    model    = cfg["model_class"](backbone_name=backbone_name).to(DEVICE)
    loaders  = loaders_dual if multitask else loaders_single

    koa_weights = torch.tensor(Config.KOA_CLASS_WEIGHTS, dtype=torch.float32).to(DEVICE)
    if multitask:
        criterion = MultiTaskLoss(device=DEVICE)
        train_fn  = _train_multi_task_epoch
    else:
        criterion = nn.CrossEntropyLoss(weight=koa_weights, label_smoothing=Config.LABEL_SMOOTHING)
        train_fn  = _train_single_task_epoch

    optimizer  = AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler  = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    early_stop = EarlyStopping(patience=5, mode="max")
    best_qwk   = 0.0
    best_state = None
    ckpt_dir   = Config.CHECKPOINT_DIR / "ablation" / f"config_{cfg['id']}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        tr_acc, _, _        = train_fn(model, loaders["train"], criterion, optimizer, train=True)
        vl_acc, vp, vl      = train_fn(model, loaders["val"],   criterion, optimizer, train=False)
        vl_qwk = float(quadratic_weighted_kappa(np.array(vl), np.array(vp)))
        scheduler.step(vl_qwk)
        print(f"     Epoch {epoch:2d}/{EPOCHS} │ Val KOA={vl_acc:.2f}% QWK={vl_qwk:.4f}")
        if vl_qwk > best_qwk:
            best_qwk  = vl_qwk
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            save_checkpoint({"model_state_dict": best_state}, ckpt_dir, "best.pth")
        if early_stop(vl_qwk):
            print(f"     Early stopping at epoch {epoch}")
            break

    # Test
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    ts_preds, ts_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loaders["test"], desc="     [test]", leave=False):
            if multitask:
                images = batch["image"].to(DEVICE)
                _, koa_out = model(images)
                ts_preds.extend(koa_out.argmax(1).cpu().numpy())
                ts_labels.extend(batch["koa_label"].numpy())
            else:
                images, labels, _ = batch
                images = images.to(DEVICE)
                ts_preds.extend(model(images).argmax(1).cpu().numpy())
                ts_labels.extend(labels.numpy())

    m = multiclass_metrics(np.array(ts_labels), np.array(ts_preds))
    print(f"     Test: Acc={m['accuracy']*100:.2f}%  QWK={m['qwk']:.4f}  F1={m['macro_f1']:.4f}")

    return {"name": label, **m, "params_m": sum(p.numel() for p in model.parameters()) / 1e6}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args(args_list=None):
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument(
        "--backbone",
        type=str,
        default=Config.BACKBONE,
        choices=Config.AVAILABLE_EFFICIENTNET_BACKBONES,
        help="Backbone to use in ablation experiments",
    )
    parser.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                        help="Use data/preprocessed/KOA_kaggle")
    parser.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                        help="Use data/raw/KOA_kaggle")
    parser.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
    return parser.parse_args(args_list)


def run_ablation(args=None):
    if args is None:
        if "ipykernel" in sys.modules:
            args = _parse_args([])
        else:
            args = _parse_args()
    args.backbone = getattr(args, "backbone", Config.BACKBONE)
    args.use_preprocessed = getattr(args, "use_preprocessed", Config.USE_PREPROCESSED_DATA)

    backbone_name = args.backbone
    koa_root = Config.get_koa_data_dir(use_preprocessed=args.use_preprocessed)
    set_all_seeds(Config.SEED)

    print("\n" + "=" * 60)
    print("  Phase 8: Ablation Study")
    print("=" * 60)
    print(f"  Backbone: {backbone_name}")
    print(f"  KOA root: {koa_root}")

    if not Config.PSEUDO_LABELS_PATH.exists():
        print(f"✗ Pseudo-labels not found. Run: python src/pseudo_label.py first.")
        sys.exit(1)

    # ── Single-task loaders (for configs 1 & 2) ───────────────────────────────
    loaders_single = {
        split: DataLoader(
            KOADataset(koa_root, split=split, transform=get_transforms(split)),
            batch_size=BATCH, shuffle=(split == "train"), num_workers=Config.NUM_WORKERS,
        )
        for split in ["train", "val", "test"]
    }

    # ── Dual-label loaders (for configs 3 & 4) ───────────────────────────────
    loaders_dual = {
        split: DataLoader(
            DualLabelDataset(koa_root, Config.PSEUDO_LABELS_PATH, split=split,
                             transform=get_transforms(split)),
            batch_size=BATCH, shuffle=(split == "train"), num_workers=Config.NUM_WORKERS,
        )
        for split in ["train", "val", "test"]
    }

    all_results = []
    for cfg in ABLATION_CONFIGS:
        r = _run_ablation_config(cfg, loaders_single, loaders_dual, backbone_name=backbone_name)
        all_results.append(r)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ABLATION STUDY RESULTS (KOA Performance on Test Set)")
    print_results_table(all_results)

    out = Config.RESULTS_DIR / "phase3_multitask" / "ablation_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"  Saved → {out}\n")

    return all_results


if __name__ == "__main__":
    run_ablation()
