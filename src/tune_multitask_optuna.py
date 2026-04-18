"""
src/tune_multitask_optuna.py — Optuna hyperparameter tuning for multi-task training.

This script searches training and loss hyperparameters to maximize KOA QWK on
validation data, using the existing multi-task pipeline components.

Usage:
    python src/tune_multitask_optuna.py --trials 30 --epochs 12
    python src/tune_multitask_optuna.py --trials 50 --epochs 20 --timeout 14400
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import DualLabelDataset, get_transforms
from src.models import MultiTaskKneeModel, MultiTaskLoss
from src.train_multitask import build_optimizer, run_epoch, set_backbone_trainable
from src.utils import EarlyStopping, set_all_seeds
from src.evaluate import quadratic_weighted_kappa

try:
    import optuna
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Optuna is not installed. Install it with: pip install optuna"
    ) from exc


def parse_args():
    p = argparse.ArgumentParser(description="Optuna tuning for multi-task KOA QWK")
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--timeout", type=int, default=0,
                   help="Timeout in seconds. 0 means no timeout")
    p.add_argument("--seed", type=int, default=Config.SEED)
    p.add_argument("--study_name", type=str, default="multitask_qwk_tuning")
    p.add_argument("--storage", type=str, default="",
                   help="Optional Optuna storage URI, e.g. sqlite:///optuna.db")
    p.add_argument("--num_workers", type=int, default=Config.NUM_WORKERS)
    p.add_argument(
        "--backbones",
        type=str,
        default=",".join(Config.AVAILABLE_EFFICIENTNET_BACKBONES),
        help="Comma-separated multitask backbones to search, e.g. efficientnet_b3,efficientnet_b4",
    )
    p.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                   help="Use data/preprocessed/KOA_kaggle")
    p.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                   help="Use data/raw/KOA_kaggle")
    p.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
    return p.parse_args()


def _build_loaders(batch_size: int, use_weighted_sampler: bool, num_workers: int, koa_root: Path):
    train_ds = DualLabelDataset(
        koa_root=koa_root,
        pseudo_labels_path=Config.PSEUDO_LABELS_PATH,
        split="train",
        transform=get_transforms("train"),
    )
    val_ds = DualLabelDataset(
        koa_root=koa_root,
        pseudo_labels_path=Config.PSEUDO_LABELS_PATH,
        split="val",
        transform=get_transforms("val"),
    )

    if use_weighted_sampler:
        kop_labels = np.array(train_ds.get_kop_labels(), dtype=np.int64)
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
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                sampler=sampler,
                shuffle=False,
                num_workers=num_workers,
            )
        else:
            train_loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
            )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    # Pseudo-derived KOP class weights.
    train_kop = np.array(train_ds.get_kop_labels(), dtype=np.int64)
    counts = np.bincount(train_kop, minlength=Config.KOP_CLASSES).astype(np.float64)
    counts = np.where(counts == 0, 1.0, counts)
    raw_cls_w = counts.sum() / (len(counts) * counts)
    raw_cls_w = np.clip(raw_cls_w, 1.0, 12.0)

    return train_loader, val_loader, raw_cls_w.tolist()


def run_tuning(args):
    if not Config.PSEUDO_LABELS_PATH.exists():
        raise FileNotFoundError(
            f"Pseudo-label file missing: {Config.PSEUDO_LABELS_PATH}. Run pseudo labeling first."
        )

    device = Config.DEVICE
    cache = {}
    koa_root = Config.get_koa_data_dir(use_preprocessed=args.use_preprocessed)
    candidate_backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    if not candidate_backbones:
        raise ValueError("No valid backbones provided for tuning")

    print(f"Using KOA root for tuning: {koa_root}")

    def objective(trial: "optuna.Trial"):
        # Search space
        lr = trial.suggest_float("lr", 3e-5, 6e-4, log=True)
        wd = trial.suggest_float("wd", 1e-6, 5e-3, log=True)
        alpha = trial.suggest_float("alpha", 0.10, 0.40)
        beta = 1.0 - alpha
        dropout = trial.suggest_float("dropout", 0.20, 0.50)
        label_smoothing = trial.suggest_float("label_smoothing", 0.02, 0.20)

        batch_size = trial.suggest_categorical("batch_size", [8, 16])
        use_weighted_sampler = trial.suggest_categorical("use_weighted_sampler", [True, False])

        kop_loss_mode = trial.suggest_categorical("kop_loss_mode", ["ce", "confidence_weighted_ce"])
        kop_loss_type = trial.suggest_categorical("kop_loss_type", ["ce", "focal"])
        if kop_loss_type == "focal":
            focal_alpha = trial.suggest_float("focal_alpha", 0.20, 0.35)
            focal_gamma = trial.suggest_float("focal_gamma", 1.5, 3.0)
        else:
            focal_alpha = Config.KOP_FOCAL_ALPHA
            focal_gamma = Config.KOP_FOCAL_GAMMA
        kop_confidence_power = trial.suggest_float("kop_confidence_power", 1.0, 2.5)
        kop_positive_boost = trial.suggest_float("kop_positive_boost", 2.0, 12.0)

        freeze_backbone_epochs = trial.suggest_int("freeze_backbone_epochs", 0, 4)
        backbone_lr_scale = trial.suggest_float("backbone_lr_scale", 0.05, 0.5)
        backbone = trial.suggest_categorical("backbone", candidate_backbones)

        set_all_seeds(args.seed + trial.number)

        key = (batch_size, use_weighted_sampler)
        if key not in cache:
            cache[key] = _build_loaders(
                batch_size=batch_size,
                use_weighted_sampler=use_weighted_sampler,
                num_workers=args.num_workers,
                koa_root=koa_root,
            )
        train_loader, val_loader, kop_class_weights = cache[key]

        model = MultiTaskKneeModel(
            backbone_name=backbone,
            pretrained=True,
            dropout=dropout,
        ).to(device)

        set_backbone_trainable(model, trainable=(freeze_backbone_epochs <= 0))

        criterion = MultiTaskLoss(
            alpha=alpha,
            beta=beta,
            device=device,
            label_smoothing=label_smoothing,
            kop_class_weights=kop_class_weights,
            kop_loss_type=kop_loss_type,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
        )

        optimizer = build_optimizer(
            model,
            head_lr=lr,
            weight_decay=wd,
            backbone_lr_scale=backbone_lr_scale,
        )
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
        early_stop = EarlyStopping(patience=args.patience, mode="max")

        best_qwk = 0.0

        for epoch in range(1, args.epochs + 1):
            if freeze_backbone_epochs > 0 and epoch == freeze_backbone_epochs + 1:
                set_backbone_trainable(model, trainable=True)
                optimizer = build_optimizer(
                    model,
                    head_lr=lr,
                    weight_decay=wd,
                    backbone_lr_scale=backbone_lr_scale,
                )
                scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

            run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                train=True,
                kop_loss_mode=kop_loss_mode,
                kop_confidence_power=kop_confidence_power,
                kop_positive_boost=kop_positive_boost,
            )

            val_epoch = run_epoch(
                model,
                val_loader,
                criterion,
                optimizer,
                device,
                train=False,
                kop_loss_mode=kop_loss_mode,
                kop_confidence_power=kop_confidence_power,
                kop_positive_boost=kop_positive_boost,
            )

            val_qwk = float(quadratic_weighted_kappa(val_epoch["koa_labels"], val_epoch["koa_preds"]))
            scheduler.step(val_qwk)

            if val_qwk > best_qwk:
                best_qwk = val_qwk

            trial.report(best_qwk, step=epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

            if early_stop(val_qwk):
                break

        return best_qwk

    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)

    if args.storage:
        study = optuna.create_study(
            study_name=args.study_name,
            storage=args.storage,
            load_if_exists=True,
            direction="maximize",
            pruner=pruner,
        )
    else:
        study = optuna.create_study(
            study_name=args.study_name,
            direction="maximize",
            pruner=pruner,
        )

    timeout = None if args.timeout <= 0 else args.timeout
    study.optimize(objective, n_trials=args.trials, timeout=timeout)

    out_dir = Config.RESULTS_DIR / "phase3_multitask"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_payload = {
        "study_name": args.study_name,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "n_trials": len(study.trials),
    }

    with open(out_dir / "optuna_best_params.json", "w") as f:
        json.dump(best_payload, f, indent=2)

    trial_rows = []
    for t in study.trials:
        trial_rows.append({
            "number": t.number,
            "state": str(t.state),
            "value": t.value,
            "params": t.params,
        })

    with open(out_dir / "optuna_trials.json", "w") as f:
        json.dump(trial_rows, f, indent=2)

    print("\n" + "=" * 60)
    print("  Optuna tuning complete")
    print("=" * 60)
    print(f"  Best KOA QWK : {study.best_value:.4f}")
    print("  Best params  :")
    for k, v in study.best_params.items():
        print(f"    {k}: {v}")
    print(f"  Saved        : {out_dir / 'optuna_best_params.json'}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_tuning(parse_args())
