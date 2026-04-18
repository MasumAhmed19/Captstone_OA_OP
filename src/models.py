"""
src/models.py — All model architectures for the Knee Research Project.

Includes:
    ChannelAttention       — Channel-wise attention (CBAM component)
    SpatialAttention       — Spatial attention (CBAM component)
    CBAM                   — Convolutional Block Attention Module
    BinaryKOPTeacher       — EfficientNet-B0..B4 teacher for binary KOP
    SingleTaskBaseline     — Configurable single-task baseline (any backbone)
    MultiTaskKneeModel     — EfficientNet-B0..B4 + CBAM + dual-head (main model)
    FocalLoss              — Imbalance-aware focal objective for KOP task
    MultiTaskLoss          — Weighted KOP + KOA combined loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Optional

from src.config import Config


# ─────────────────────────────────────────────────────────────────────────────
# CBAM Attention
# ─────────────────────────────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style channel attention.
    Uses both average-pool and max-pool paths (per CBAM paper).
    """

    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(in_channels // reduction, 8)   # guard against very small channels
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, in_channels, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg = self.fc(self.avg_pool(x).view(b, c))
        mx  = self.fc(self.max_pool(x).view(b, c))
        attn = self.sigmoid(avg + mx).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    """Spatial attention — highlights which spatial locations to attend."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv    = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        cat  = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(cat))
        return x * attn


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (Woo et al., 2018).
    Applies channel attention then spatial attention sequentially.
    """

    def __init__(self, in_channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction)
        self.spatial_attn = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# Teacher Model — Binary KOP
# ─────────────────────────────────────────────────────────────────────────────

class BinaryKOPTeacher(nn.Module):
    """
    EfficientNet-B0..B4 fine-tuned for binary KOP classification.
    Used as the teacher to generate pseudo-labels for KOA images.

    Output: logits [B, 2]  (Normal=0, Osteoporosis=1)
    """

    def __init__(
        self,
        pretrained: bool = True,
        dropout: float = Config.DROPOUT,
        backbone_name: str = Config.TEACHER_BACKBONE,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,           # Remove classifier head
        )
        feat_dim = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.67),
            nn.Linear(512, Config.KOP_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)          # [B, feat_dim]
        return self.classifier(features)     # [B, 2]


# ─────────────────────────────────────────────────────────────────────────────
# Single-Task Baseline
# ─────────────────────────────────────────────────────────────────────────────

class SingleTaskBaseline(nn.Module):
    """
    Generic single-task classifier: any timm backbone + custom head.

    Used for baseline experiments:
        - resnet50   / KOA (5-class)
        - vgg19      / KOA
        - densenet121/ KOA
        - efficientnet_b3 / KOA
        - efficientnet_b4 / KOA
        - efficientnet_b3 or b4 / KOP (binary)

    Output: logits [B, num_classes]
    """

    def __init__(
        self,
        backbone_name: str = Config.BACKBONE,
        num_classes: int = 5,
        pretrained: bool = True,
        dropout: float = Config.DROPOUT,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes   = num_classes

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )

        # Derive the feature dim by running a dummy forward pass.
        # Handles both 2D outputs (EfficientNet, ResNet → [B, C])
        # and 4D outputs (VGG, DenseNet → [B, C, H, W]) that need pooling.
        with torch.no_grad():
            dummy = torch.zeros(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            out   = self.backbone(dummy)
            if out.dim() == 4:
                feat_dim = out.shape[1]   # C in [B, C, H, W]
            else:
                feat_dim = out.shape[1]   # C in [B, C]

        self.pool = nn.AdaptiveAvgPool2d(1)   # only used for 4D outputs

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.67),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        # Handle VGG / DenseNet which return 4D feature maps
        if features.dim() == 4:
            features = self.pool(features)          # [B, C, 1, 1]
            features = features.view(features.size(0), -1)  # [B, C]
        return self.classifier(features)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Task Model (Main Contribution)
# ─────────────────────────────────────────────────────────────────────────────

class MultiTaskKneeModel(nn.Module):
    """
    EfficientNet-B0..B4 + CBAM + shared layer + dual classification heads.

    Architecture:
        backbone (EfficientNet-B0..B4, pretrained)
          └── feature maps [B, C, H, W]
              └── CBAM attention
                  └── global average pool → [B, C]
                      └── shared dense layer [B, 512]
                          ├── KOP head → logits [B, 2]   (binary)
                          └── KOA head → logits [B, 5]   (5-class)

    The shared layer forces the network to learn joint bone-texture features
    that benefit both osteoporosis detection and OA severity grading.
    """

    def __init__(
        self,
        backbone_name: str = Config.BACKBONE,
        pretrained: bool = True,
        dropout: float = Config.DROPOUT,
        shared_dim: int = 512,
    ):
        super().__init__()
        self.backbone_name = backbone_name

        # ── Backbone (feature extractor) ──────────────────────────────────
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,   # Return intermediate feature maps
            out_indices=[4],      # Last feature-map stage
        )

        # Determine channel dimension of last feature map
        with torch.no_grad():
            dummy      = torch.zeros(1, 3, Config.IMG_SIZE, Config.IMG_SIZE)
            feat_shape = self.backbone(dummy)[0].shape   # [1, C, H, W]
        feat_channels = feat_shape[1]

        # ── CBAM Attention ────────────────────────────────────────────────
        self.cbam = CBAM(in_channels=feat_channels)

        # ── Pooling ───────────────────────────────────────────────────────
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # ── Shared layer (cross-task feature sharing) ─────────────────────
        self.shared_layer = nn.Sequential(
            nn.Linear(feat_channels, shared_dim),
            nn.BatchNorm1d(shared_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Task-specific heads ───────────────────────────────────────────
        self.kop_head = nn.Linear(shared_dim, Config.KOP_CLASSES)   # [B, 2]
        self.koa_head = nn.Linear(shared_dim, Config.KOA_CLASSES)   # [B, 5]

    def forward(self, x: torch.Tensor):
        # Feature extraction
        features = self.backbone(x)[0]          # [B, C, H, W]

        # Attention
        features = self.cbam(features)           # [B, C, H, W]

        # Pool + flatten
        features = self.global_pool(features)    # [B, C, 1, 1]
        features = features.view(features.size(0), -1)   # [B, C]

        # Shared representation
        shared = self.shared_layer(features)     # [B, 512]

        # Dual outputs
        kop_logits = self.kop_head(shared)       # [B, 2]
        koa_logits = self.koa_head(shared)       # [B, 5]

        return kop_logits, koa_logits

    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Return post-CBAM feature maps (used by Grad-CAM)."""
        features = self.backbone(x)[0]
        return self.cbam(features)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ─────────────────────────────────────────────────────────────────────────────
# Multi-Task Loss
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """Cross-entropy focal loss with optional class balancing weights."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        focal = self.alpha * ((1.0 - pt) ** self.gamma) * ce

        if self.reduction == "none":
            return focal
        if self.reduction == "sum":
            return focal.sum()
        return focal.mean()

class MultiTaskLoss(nn.Module):
    """
    Weighted combination of binary KOP and 5-class KOA losses.

        total = alpha * L_kop + beta * L_koa

    KOA loss uses label smoothing to handle KL grade 1/2 inter-rater ambiguity.
    Both losses use class weights to address class imbalance.
    """

    def __init__(
        self,
        alpha: float = Config.ALPHA,
        beta:  float = Config.BETA,
        device: torch.device = Config.DEVICE,
        label_smoothing: float = Config.LABEL_SMOOTHING,
        kop_class_weights: Optional[list] = None,
        kop_loss_type: str = Config.MULTITASK_KOP_LOSS_TYPE,
        focal_alpha: float = Config.KOP_FOCAL_ALPHA,
        focal_gamma: float = Config.KOP_FOCAL_GAMMA,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta  = beta
        self.kop_loss_type = kop_loss_type

        if kop_class_weights is None:
            kop_class_weights = Config.KOP_CLASS_WEIGHTS

        kop_weights = torch.tensor(kop_class_weights, dtype=torch.float32).to(device)
        koa_weights = torch.tensor(Config.KOA_CLASS_WEIGHTS, dtype=torch.float32).to(device)

        # Keep reduction="none" so training can apply per-sample pseudo-label weights.
        if self.kop_loss_type == "focal":
            self.kop_criterion = FocalLoss(
                alpha=focal_alpha,
                gamma=focal_gamma,
                weight=kop_weights,
                reduction="none",
            )
        else:
            self.kop_criterion = nn.CrossEntropyLoss(
                weight=kop_weights,
                reduction="none",
                label_smoothing=label_smoothing,
            )
        self.koa_criterion = nn.CrossEntropyLoss(
            weight=koa_weights,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        kop_pred: torch.Tensor,    # [B, 2]
        koa_pred: torch.Tensor,    # [B, 5]
        kop_true: torch.Tensor,    # [B]
        koa_true: torch.Tensor,    # [B]
        kop_sample_weights: Optional[torch.Tensor] = None,  # [B]
    ):
        loss_kop_vec = self.kop_criterion(kop_pred, kop_true)
        if kop_sample_weights is not None:
            # Normalize around 1.0 to keep the global loss scale stable.
            w = kop_sample_weights / (kop_sample_weights.mean() + 1e-8)
            loss_kop = (loss_kop_vec * w).mean()
        else:
            loss_kop = loss_kop_vec.mean()
        loss_koa = self.koa_criterion(koa_pred, koa_true)
        total    = self.alpha * loss_kop + self.beta * loss_koa
        return total, loss_kop, loss_koa


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    device = Config.DEVICE
    x      = torch.randn(2, 3, Config.IMG_SIZE, Config.IMG_SIZE).to(device)

    print("── models.py self-test ─────────────────────────────────")

    teacher = BinaryKOPTeacher(pretrained=False).to(device)
    out     = teacher(x)
    print(f"✓ BinaryKOPTeacher  output: {out.shape}")

    baseline = SingleTaskBaseline(Config.BACKBONE, num_classes=5, pretrained=False).to(device)
    out      = baseline(x)
    print(f"✓ SingleTaskBaseline output: {out.shape}  params: {baseline.num_parameters():,}")

    model = MultiTaskKneeModel(pretrained=False).to(device)
    kop, koa = model(x)
    print(f"✓ MultiTaskKneeModel KOP: {kop.shape}  KOA: {koa.shape}  params: {model.num_parameters():,}")

    criterion = MultiTaskLoss(device=device)
    kop_lbl = torch.randint(0, 2, (2,)).to(device)
    koa_lbl = torch.randint(0, 5, (2,)).to(device)
    total, lkop, lkoa = criterion(kop, koa, kop_lbl, koa_lbl)
    print(f"✓ MultiTaskLoss  total={total.item():.4f}  kop={lkop.item():.4f}  koa={lkoa.item():.4f}")

    print("── Done ──")
