"""
src/ensemble_koa.py — KOA ensemble evaluation across baseline/multitask checkpoints.

Averages class probabilities from multiple trained models and evaluates KOA metrics.

Usage:
    python src/ensemble_koa.py
    python src/ensemble_koa.py --models efficientnet_b4,densenet121,multitask
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import KOADataset, get_transforms
from src.evaluate import multiclass_metrics, print_metrics
from src.models import MultiTaskKneeModel, SingleTaskBaseline
from src.utils import load_checkpoint


BASELINE_BACKBONES = {
    "resnet50": "resnet50",
    "vgg19": "vgg19",
    "densenet121": "densenet121",
    "efficientnet_b3": "efficientnet_b3",
    "efficientnet_b4": "efficientnet_b4",
}


def parse_args():
    p = argparse.ArgumentParser(description="KOA ensemble inference")
    p.add_argument(
        "--models",
        type=str,
        default="efficientnet_b4,densenet121,multitask",
        help="Comma-separated names from: resnet50,vgg19,densenet121,efficientnet_b3,efficientnet_b4,multitask",
    )
    p.add_argument("--batch_size", type=int, default=Config.BATCH_SIZE)
    p.add_argument("--save_json", action="store_true", default=True)
    p.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                   help="Evaluate on data/preprocessed/KOA_kaggle")
    p.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                   help="Evaluate on data/raw/KOA_kaggle")
    p.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
    return p.parse_args()


def _load_model(model_name: str, device: torch.device):
    if model_name == "multitask":
        ckpt_path = Config.CHECKPOINT_DIR / "multitask" / "best.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing multitask checkpoint: {ckpt_path}")
        meta = torch.load(ckpt_path, map_location="cpu")
        mt_backbone = meta.get("backbone", Config.BACKBONE)
        model = MultiTaskKneeModel(backbone_name=mt_backbone, pretrained=False).to(device)
        load_checkpoint(ckpt_path, model, device=device)
        return model, ckpt_path

    if model_name not in BASELINE_BACKBONES:
        raise ValueError(f"Unknown model name: {model_name}")

    model = SingleTaskBaseline(
        backbone_name=BASELINE_BACKBONES[model_name],
        num_classes=Config.KOA_CLASSES,
        pretrained=False,
    ).to(device)
    ckpt_path = Config.CHECKPOINT_DIR / "baselines" / model_name / "best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing baseline checkpoint: {ckpt_path}")
    load_checkpoint(ckpt_path, model, device=device)
    return model, ckpt_path


@torch.no_grad()
def _predict_probs(model_name: str, model: torch.nn.Module, loader, device: torch.device):
    model.eval()
    probs_all, labels_all = [], []

    for images, labels, _ in tqdm(loader, desc=f"[{model_name}]", leave=False):
        images = images.to(device)

        if model_name == "multitask":
            _, koa_logits = model(images)
        else:
            koa_logits = model(images)

        probs = torch.softmax(koa_logits, dim=1).cpu().numpy()
        probs_all.append(probs)
        labels_all.append(labels.numpy())

    probs_np = np.concatenate(probs_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)
    return probs_np, labels_np


def run_ensemble(args):
    device = Config.DEVICE
    koa_root = Config.get_koa_data_dir(use_preprocessed=args.use_preprocessed)
    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    if not selected:
        raise ValueError("No models were selected for ensemble")

    test_loader = DataLoader(
        KOADataset(koa_root, split="test", transform=get_transforms("test")),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )

    all_probs = []
    labels_ref = None
    individual_results = []
    model_paths = {}

    print("\n" + "=" * 60)
    print("  KOA Ensemble Evaluation")
    print("=" * 60)
    print(f"  KOA root: {koa_root}")

    for name in selected:
        model, ckpt_path = _load_model(name, device)
        model_paths[name] = str(ckpt_path)

        probs, labels = _predict_probs(name, model, test_loader, device)
        preds = np.argmax(probs, axis=1)
        metrics = multiclass_metrics(labels, preds)
        individual_results.append({"model": name, **metrics})

        if labels_ref is None:
            labels_ref = labels
        else:
            if not np.array_equal(labels_ref, labels):
                raise RuntimeError("Label ordering mismatch across model predictions")

        all_probs.append(probs)

        print(f"  {name:15s} -> Acc={metrics['accuracy']*100:.2f}% QWK={metrics['qwk']:.4f}")

    ensemble_probs = np.mean(np.stack(all_probs, axis=0), axis=0)
    ensemble_preds = np.argmax(ensemble_probs, axis=1)
    ensemble_metrics = multiclass_metrics(labels_ref, ensemble_preds)

    print("\n  Ensemble result:")
    print_metrics(ensemble_metrics)

    if args.save_json:
        out_dir = Config.RESULTS_DIR / "phase3_multitask"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "koa_ensemble_results.json"
        payload = {
            "models": selected,
            "checkpoints": model_paths,
            "individual": individual_results,
            "ensemble": ensemble_metrics,
        }
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved ensemble report: {out_path}")


if __name__ == "__main__":
    run_ensemble(parse_args())
