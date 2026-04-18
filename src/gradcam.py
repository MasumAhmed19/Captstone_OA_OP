"""
src/gradcam.py — Phase 7: Grad-CAM visualization and Clinical Attention Score.

Generates Grad-CAM heatmaps for both KOP and KOA classification heads
of the multi-task model. Computes the novel Clinical Attention Score (CAS)
metric — IoU between the Grad-CAM activation and the expected clinical ROI.

Usage:
    python src/gradcam.py
    python src/gradcam.py --num_samples 100 --split test
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.dataset import DualLabelDataset, get_transforms
from src.models import MultiTaskKneeModel
from src.utils import load_checkpoint, set_all_seeds


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM implementation (no external library needed)
# ─────────────────────────────────────────────────────────────────────────────

class GradCAM:
    """
    Pure-PyTorch Grad-CAM implementation.

    Works with any model and any target layer, as long as the target
    layer produces a 4-D feature map [B, C, H, W].
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self._gradients: Optional[torch.Tensor] = None
        self._activations: Optional[torch.Tensor] = None
        self._hooks: List = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_, __, output):
            self._activations = output.detach()

        def backward_hook(_, __, grad_output):
            self._gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,        # [1, C, H, W]
        target_index: Optional[int] = None, # class index; None = use argmax
        output_size: Tuple[int, int] = (Config.IMG_SIZE, Config.IMG_SIZE),
    ) -> np.ndarray:
        """
        Compute Grad-CAM for a single image.

        Returns:
            cam: np.ndarray [H, W] normalised to [0, 1]
        """
        self.model.eval()
        input_tensor = input_tensor.requires_grad_(True)
        output = self.model(input_tensor)

        # output may be a tuple (multi-task)
        if isinstance(output, tuple):
            raise ValueError(
                "Use KOPWrapper or KOAWrapper for multi-task models; "
                "see MultiTaskGradCAM below."
            )

        if target_index is None:
            target_index = output.argmax(dim=1).item()

        score = output[0, target_index]
        self.model.zero_grad()
        score.backward()

        grads  = self._gradients[0]       # [C, h, w]
        acts   = self._activations[0]     # [C, h, w]
        weights = grads.mean(dim=(1, 2))  # [C]

        cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))  # [h, w]
        cam_np = cam.cpu().numpy()
        cam_np = cv2.resize(cam_np, (output_size[1], output_size[0]))
        cam_np = cam_np - cam_np.min()
        cam_np = cam_np / (cam_np.max() + 1e-8)
        return cam_np.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-task Grad-CAM wrapper
# ─────────────────────────────────────────────────────────────────────────────

class _KOPWrapper(nn.Module):
    """Wraps MultiTaskKneeModel to return only KOP logits (for Grad-CAM)."""
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        kop, _ = self.model(x)
        return kop


class _KOAWrapper(nn.Module):
    """Wraps MultiTaskKneeModel to return only KOA logits (for Grad-CAM)."""
    def __init__(self, model):
        super().__init__()
        self.model = model
    def forward(self, x):
        _, koa = self.model(x)
        return koa


class MultiTaskGradCAM:
    """Generate separate Grad-CAMs for KOP and KOA heads of MultiTaskKneeModel."""

    def __init__(self, model: MultiTaskKneeModel):
        # Target layer: CBAM output (last attended feature map)
        target_layer = model.cbam.spatial_attn.conv  # last conv in spatial attention

        self.kop_cam = GradCAM(_KOPWrapper(model), target_layer)
        self.koa_cam = GradCAM(_KOAWrapper(model), target_layer)

    def generate(
        self,
        input_tensor: torch.Tensor,  # [1, 3, H, W]
        kop_target: Optional[int] = None,
        koa_target: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns: (kop_cam, koa_cam) each as np.ndarray [H, W] in [0,1]
        """
        cam_kop = self.kop_cam.generate(input_tensor, kop_target)
        cam_koa = self.koa_cam.generate(input_tensor, koa_target)
        return cam_kop, cam_koa

    def cleanup(self):
        self.kop_cam.remove_hooks()
        self.koa_cam.remove_hooks()


# ─────────────────────────────────────────────────────────────────────────────
# Clinical Attention Score (novel metric)
# ─────────────────────────────────────────────────────────────────────────────

def clinical_attention_score(
    cam: np.ndarray,
    threshold: float = 0.5,
    roi_margin: float = 0.2,
) -> float:
    """
    Clinical Attention Score (CAS) — measures how well the Grad-CAM
    focuses on the clinically relevant knee joint region.

    The ROI is defined as the central (1 - 2*margin) × (1 - 2*margin)
    region of the image, where bones, joint space, and osteophytes are
    typically located in standardised AP knee X-rays.

    Returns:
        IoU (Intersection over Union) between binarised CAM and ROI mask.
        Range: [0, 1]. Higher = model attends to clinically correct regions.
    """
    h, w = cam.shape

    # Build ROI mask
    roi = np.zeros((h, w), dtype=np.float32)
    y1, y2 = int(h * roi_margin), int(h * (1 - roi_margin))
    x1, x2 = int(w * roi_margin), int(w * (1 - roi_margin))
    roi[y1:y2, x1:x2] = 1.0

    # Binarise CAM
    cam_bin = (cam >= threshold).astype(np.float32)

    intersection = (cam_bin * roi).sum()
    union        = ((cam_bin + roi) > 0).astype(float).sum()

    return float(intersection / (union + 1e-8))


# ─────────────────────────────────────────────────────────────────────────────
# Visualisation utilities
# ─────────────────────────────────────────────────────────────────────────────

def overlay_cam(image_np: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap on the original image.

    Args:
        image_np : [H, W, 3] in [0, 1] float
        cam      : [H, W] in [0, 1] float
        alpha    : blend factor

    Returns:
        [H, W, 3] uint8
    """
    heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0

    overlay = alpha * heatmap + (1 - alpha) * image_np
    overlay = np.clip(overlay, 0, 1)
    return (overlay * 255).astype(np.uint8)


def plot_gradcam_comparison(
    image_np: np.ndarray,
    kop_cam: np.ndarray,
    koa_cam: np.ndarray,
    kop_label: int,
    koa_label: int,
    kop_cas: float,
    koa_cas: float,
    save_path: Optional[Path] = None,
    title: str = "",
) -> None:
    """
    3-panel figure: original | KOP Grad-CAM | KOA Grad-CAM.
    Annotated with labels and Clinical Attention Scores.
    """
    kop_overlay = overlay_cam(image_np, kop_cam)
    koa_overlay = overlay_cam(image_np, koa_cam)

    kop_name = Config.KOP_CLASS_NAMES[kop_label]
    koa_name = Config.KOA_GRADE_NAMES[koa_label]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title or f"KOP: {kop_name}  |  KOA: {koa_name}", fontsize=13, fontweight="bold")

    axes[0].imshow(image_np)
    axes[0].set_title("Original X-ray", fontsize=11)

    axes[1].imshow(kop_overlay)
    axes[1].set_title(f"KOP Attention\nPred: {kop_name}\nCAS: {kop_cas:.3f}", fontsize=10)

    axes[2].imshow(koa_overlay)
    axes[2].set_title(f"KOA Attention\nPred: {koa_name}\nCAS: {koa_cas:.3f}", fontsize=10)

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"  Saved: {save_path}")

    plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Batch analysis
# ─────────────────────────────────────────────────────────────────────────────

def run_gradcam_analysis(args=None):
    device = Config.DEVICE
    use_preprocessed = getattr(args, "use_preprocessed", Config.USE_PREPROCESSED_DATA)
    koa_root = Config.get_koa_data_dir(use_preprocessed=use_preprocessed)

    print("\n" + "=" * 60)
    print("  Phase 7: Grad-CAM Analysis & Clinical Attention Score")
    print("=" * 60)
    print(f"  KOA root       : {koa_root}")

    # ── Load model ────────────────────────────────────────────────────────────
    model_path = Config.CHECKPOINT_DIR / "multitask" / "best.pth"
    if not model_path.exists():
        print(f"✗ Checkpoint not found: {model_path}")
        print("  Run: python src/train_multitask.py  first.")
        sys.exit(1)

    ckpt_meta = torch.load(model_path, map_location="cpu")
    model_backbone = ckpt_meta.get("backbone", Config.BACKBONE)

    model = MultiTaskKneeModel(backbone_name=model_backbone, pretrained=False).to(device)
    ckpt  = load_checkpoint(model_path, model, device=device)
    model.eval()
    print(f"  Model backbone: {model_backbone}")
    print(f"  Model loaded from epoch {ckpt.get('epoch', '?')}")

    num_samples = getattr(args, "num_samples", 50)
    split       = getattr(args, "split", "test")
    save_dir    = Config.RESULTS_DIR / "phase4_xai"
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Dataset ───────────────────────────────────────────────────────────────
    try:
        ds = DualLabelDataset(
            koa_root=koa_root,
            pseudo_labels_path=Config.PSEUDO_LABELS_PATH,
            split=split,
            transform=get_transforms("val"),   # no augmentation for analysis
        )
    except (RuntimeError, FileNotFoundError) as e:
        print(f"✗ {e}")
        sys.exit(1)

    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=True, num_workers=0)

    # ── Grad-CAM setup ────────────────────────────────────────────────────────
    gradcam = MultiTaskGradCAM(model)

    kop_cas_scores, koa_cas_scores = [], []
    count = 0

    for batch in tqdm(loader, desc="  Generating Grad-CAM", total=min(num_samples, len(ds))):
        if count >= num_samples:
            break

        image_tensor = batch["image"].to(device)  # [1, 3, H, W]
        kop_lbl      = int(batch["kop_label"].item())
        koa_lbl      = int(batch["koa_label"].item())

        kop_cam, koa_cam = gradcam.generate(image_tensor)

        kop_cas = clinical_attention_score(kop_cam)
        koa_cas = clinical_attention_score(koa_cam)
        kop_cas_scores.append(kop_cas)
        koa_cas_scores.append(koa_cas)

        # Save first N visualisations for the paper
        if count < 10:
            # Denormalise image for display
            img = image_tensor[0].detach().cpu().permute(1, 2, 0).numpy()
            mean = np.array(Config.NORM_MEAN)
            std  = np.array(Config.NORM_STD)
            img  = std * img + mean
            img  = np.clip(img, 0, 1)

            plot_gradcam_comparison(
                img, kop_cam, koa_cam,
                kop_lbl, koa_lbl,
                kop_cas, koa_cas,
                save_path=save_dir / f"gradcam_sample_{count:02d}.png",
            )

        count += 1

    gradcam.cleanup()

    # ── Summary ───────────────────────────────────────────────────────────────
    kop_arr = np.array(kop_cas_scores)
    koa_arr = np.array(koa_cas_scores)

    print(f"\n  {'─'*50}")
    print(f"  Clinical Attention Score Summary  (n={count})")
    print(f"  {'─'*50}")
    print(f"  Task         Mean ± Std    Min    Max")
    print(f"  KOP          {kop_arr.mean():.3f} ± {kop_arr.std():.3f}   "
          f"{kop_arr.min():.3f}  {kop_arr.max():.3f}")
    print(f"  KOA          {koa_arr.mean():.3f} ± {koa_arr.std():.3f}   "
          f"{koa_arr.min():.3f}  {koa_arr.max():.3f}")

    # ── Plot distribution ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Clinical Attention Score Distribution", fontweight="bold")
    for ax, scores, label, color in [
        (axes[0], kop_cas_scores, "KOP (Osteoporosis)", "#8e44ad"),
        (axes[1], koa_cas_scores, "KOA (Arthritis)",   "#27ae60"),
    ]:
        ax.hist(scores, bins=15, color=color, edgecolor="white", alpha=0.85)
        ax.axvline(np.mean(scores), color="red", linestyle="--", label=f"Mean={np.mean(scores):.3f}")
        ax.set_title(label); ax.set_xlabel("CAS (IoU)"); ax.set_ylabel("Count")
        ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "cas_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()

    import json
    results = {
        "num_samples"      : count,
        "kop_cas_mean"     : float(kop_arr.mean()),
        "kop_cas_std"      : float(kop_arr.std()),
        "koa_cas_mean"     : float(koa_arr.mean()),
        "koa_cas_std"      : float(koa_arr.std()),
        "kop_cas_scores"   : kop_cas_scores,
        "koa_cas_scores"   : koa_cas_scores,
    }
    with open(save_dir / "cas_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  ✓ Results saved → {save_dir}")
    print(f"{'='*60}\n")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Grad-CAM analysis for multi-task model")
    p.add_argument("--num_samples", type=int, default=50)
    p.add_argument("--split",       type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--seed",        type=int, default=Config.SEED)
    p.add_argument("--use_preprocessed", dest="use_preprocessed", action="store_true",
                   help="Run on data/preprocessed/KOA_kaggle")
    p.add_argument("--use_raw", dest="use_preprocessed", action="store_false",
                   help="Run on data/raw/KOA_kaggle")
    p.set_defaults(use_preprocessed=Config.USE_PREPROCESSED_DATA)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    set_all_seeds(args.seed)
    run_gradcam_analysis(args)
