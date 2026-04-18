"""
src/dataset.py — Dataset classes, CLAHE preprocessing, and transform factories.

Classes:
    CLAHEPreprocessor       — PIL transform applying CLAHE enhancement
    BinaryKOPDataset        — Normal / Osteoporosis labeled folders
    KOADataset              — KL grade 0-4 folders (auto-detects naming)
    DualLabelDataset        — KOA images + pseudo-label JSON
    get_transforms()        — Factory for train / val / test transforms
    create_dataloaders()    — Convenience dataloader builder
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import Config


# ─────────────────────────────────────────────────────────────────────────────
# CLAHE Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

class CLAHEPreprocessor:
    """
    Contrast Limited Adaptive Histogram Equalization for X-ray enhancement.

    Converts RGB → grayscale → CLAHE → RGB (needed for pretrained models).
    Must be applied as the FIRST transform, before any augmentation.
    """

    def __init__(
        self,
        clip_limit: float = Config.CLAHE_CLIP_LIMIT,
        tile_grid: Tuple[int, int] = Config.CLAHE_TILE_GRID,
    ):
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid

    def __call__(self, img: Image.Image) -> Image.Image:
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid,
        )
        arr = np.array(img)
        # Grayscale conversion
        if arr.ndim == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        else:
            gray = arr
        enhanced = clahe.apply(gray)
        # Back to 3-channel for pretrained models
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        return Image.fromarray(rgb)


# ─────────────────────────────────────────────────────────────────────────────
# Transform Factories
# ─────────────────────────────────────────────────────────────────────────────

def get_transforms(split: str = "train") -> transforms.Compose:
    """
    Return the appropriate torchvision transform pipeline.

    Args:
        split: 'train' | 'val' | 'test'

    Train includes random augmentations; val/test are deterministic.
    CLAHE is always applied first.
    """
    base = [
        CLAHEPreprocessor(),
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
    ]
    augment = [
        transforms.RandomHorizontalFlip(p=Config.AUG_HORIZONTAL_FLIP),
        transforms.RandomRotation(degrees=Config.AUG_ROTATION),
        transforms.ColorJitter(
            brightness=Config.AUG_BRIGHTNESS,
            contrast=Config.AUG_CONTRAST,
        ),
    ]
    normalize = [
        transforms.ToTensor(),
        transforms.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD),
    ]

    if split == "train":
        return transforms.Compose(base + augment + normalize)
    return transforms.Compose(base + normalize)


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _collect_images(folder: Path) -> List[Path]:
    """Recursively collect image files from a directory."""
    imgs = []
    for ext in _IMG_EXTS:
        imgs.extend(folder.glob(f"**/*{ext}"))
        imgs.extend(folder.glob(f"**/*{ext.upper()}"))
    return sorted(set(imgs))


# ─────────────────────────────────────────────────────────────────────────────
# Binary KOP Dataset
# ─────────────────────────────────────────────────────────────────────────────

class BinaryKOPDataset(Dataset):
    """
    Binary KOP dataset (Normal / Osteoporosis).

    Expected folder structure:
        root/
          train/  (or val/ or test/)
            normal/
              img001.jpg ...
            osteoporosis/
              img001.jpg ...

    Returns: (image_tensor, label, str(img_path))
    """

    CLASS_TO_IDX = {"normal": 0, "osteoporosis": 1}
    IDX_TO_CLASS = {0: "Normal", 1: "Osteoporosis"}

    def __init__(
        self,
        root: Path,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
    ):
        self.root      = Path(root) / split
        self.transform = transform or get_transforms(split)
        self.samples: List[Tuple[Path, int]] = []

        for cls_name, cls_idx in self.CLASS_TO_IDX.items():
            cls_dir = self.root / cls_name
            if not cls_dir.is_dir():
                # Try uppercase variant
                cls_dir = self.root / cls_name.capitalize()
            if cls_dir.is_dir():
                for img_path in _collect_images(cls_dir):
                    self.samples.append((img_path, cls_idx))

        if not self.samples:
            raise RuntimeError(
                f"No images found in {self.root}. "
                f"Ensure normal/ and osteoporosis/ subfolders exist."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path)

    def get_labels(self) -> List[int]:
        return [lbl for _, lbl in self.samples]

    def class_counts(self) -> Dict[str, int]:
        counts = {k: 0 for k in self.CLASS_TO_IDX}
        for _, lbl in self.samples:
            counts[self.IDX_TO_CLASS[lbl].lower()] += 1
        return counts


# ─────────────────────────────────────────────────────────────────────────────
# KOA Dataset
# ─────────────────────────────────────────────────────────────────────────────

class KOADataset(Dataset):
    """
    KOA dataset with Kellgren-Lawrence grades 0-4.

    Supports multiple folder naming conventions (numeric: 0-4, string:
    healthy/doubtful/minimal/moderate/severe, prefixed: grade_0 … grade_4).

    Expected folder structure:
        root/
          train/  (or val/ or test/)
            0/   (or healthy/)
              img.jpg ...
            1/   ...
            ...

    Returns: (image_tensor, koa_label, str(img_path))
    """

    def __init__(
        self,
        root: Path,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
    ):
        self.root      = Path(root) / split
        self.transform = transform or get_transforms(split)
        self.samples: List[Tuple[Path, int]] = []

        folder_map = Config.KOA_FOLDER_MAP

        for folder in sorted(self.root.iterdir()):
            if not folder.is_dir():
                continue
            folder_key = folder.name.lower()
            if folder_key in folder_map:
                grade = folder_map[folder_key]
                for img_path in _collect_images(folder):
                    self.samples.append((img_path, grade))

        if not self.samples:
            raise RuntimeError(
                f"No images found in {self.root}. "
                f"Ensure KL grade subfolders exist (e.g. 0/, 1/, … or healthy/, doubtful/, …)."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, str(img_path)

    def get_labels(self) -> List[int]:
        return [lbl for _, lbl in self.samples]

    def class_counts(self) -> Dict[int, int]:
        counts = {i: 0 for i in range(Config.KOA_CLASSES)}
        for _, lbl in self.samples:
            counts[lbl] += 1
        return counts


# ─────────────────────────────────────────────────────────────────────────────
# Dual-Label Dataset (KOA + pseudo KOP labels)
# ─────────────────────────────────────────────────────────────────────────────

class DualLabelDataset(Dataset):
    """
    Dataset that returns both KOA grade and (pseudo) binary KOP label.

    Reads KOA images from their original KOA folder structure, and looks up
    each image's KOP pseudo-label from a pre-generated JSON file.

    JSON format (created by src/pseudo_label.py):
        {
            "/abs/path/to/image.jpg": {
                "label": 0,
                "confidence": 0.97,
                "koa_grade": 2
            },
            ...
        }

    Returns a dict:
        {
            "image"     : Tensor [C, H, W],
            "koa_label" : LongTensor scalar,
            "kop_label" : LongTensor scalar,
            "kop_confidence": FloatTensor scalar,
            "path"      : str,
        }
    """

    def __init__(
        self,
        koa_root: Path,
        pseudo_labels_path: Path,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        min_confidence: float = Config.PSEUDO_CONFIDENCE_THRESHOLD,
    ):
        self.koa_root   = Path(koa_root) / split
        self.transform  = transform or get_transforms(split)
        self.samples: List[Dict] = []

        if not Path(pseudo_labels_path).is_file():
            raise FileNotFoundError(
                f"Pseudo-label file not found: {pseudo_labels_path}\n"
                "Run: python src/pseudo_label.py first."
            )

        with open(pseudo_labels_path, "r") as f:
            pseudo_labels = json.load(f)

        folder_map = Config.KOA_FOLDER_MAP

        for folder in sorted(self.koa_root.iterdir()):
            if not folder.is_dir():
                continue
            folder_key = folder.name.lower()
            if folder_key not in folder_map:
                continue
            grade = folder_map[folder_key]
            for img_path in _collect_images(folder):
                key = str(img_path)
                if key in pseudo_labels:
                    entry = pseudo_labels[key]
                    if entry.get("confidence", 0.0) >= min_confidence:
                        self.samples.append({
                            "path"      : key,
                            "koa_label" : grade,
                            "kop_label" : int(entry["label"]),
                            "kop_confidence": float(entry.get("confidence", 0.0)),
                            "source"    : str(entry.get("source", "unknown")),
                        })

        if not self.samples:
            raise RuntimeError(
                f"DualLabelDataset: no samples found.\n"
                f"KOA root : {self.koa_root}\n"
                f"Pseudo   : {pseudo_labels_path}\n"
                "Check that paths in the JSON match the actual image locations."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s     = self.samples[idx]
        image = Image.open(s["path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {
            "image"     : image,
            "koa_label" : torch.tensor(s["koa_label"], dtype=torch.long),
            "kop_label" : torch.tensor(s["kop_label"], dtype=torch.long),
            "kop_confidence": torch.tensor(s["kop_confidence"], dtype=torch.float32),
            "source"    : s["source"],
            "path"      : s["path"],
        }

    def get_koa_labels(self) -> List[int]:
        return [s["koa_label"] for s in self.samples]

    def get_kop_labels(self) -> List[int]:
        return [s["kop_label"] for s in self.samples]

    def get_kop_confidences(self) -> List[float]:
        return [s["kop_confidence"] for s in self.samples]

    def get_sources(self) -> List[str]:
        return [s["source"] for s in self.samples]


# ─────────────────────────────────────────────────────────────────────────────
# Dataloader Factory
# ─────────────────────────────────────────────────────────────────────────────

def create_dataloaders(
    dataset_class,
    dataset_kwargs: dict,
    splits: List[str] = ["train", "val", "test"],
    batch_size: int = Config.BATCH_SIZE,
    num_workers: int = Config.NUM_WORKERS,
    pin_memory: bool = True,
) -> Dict[str, DataLoader]:
    """
    Create train/val/test DataLoaders for a given Dataset class.

    Args:
        dataset_class  : e.g. BinaryKOPDataset or KOADataset
        dataset_kwargs : kwargs passed to the dataset (except 'split' and 'transform')
        splits         : list of split names to create

    Returns:
        dict with keys matching splits, values are DataLoaders.
    """
    loaders = {}
    for split in splits:
        ds = dataset_class(
            **dataset_kwargs,
            split=split,
            transform=get_transforms(split),
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=False,
        )
        print(f"  {split:5s}: {len(ds):,} images | {len(loaders[split])} batches")
    return loaders


# ─────────────────────────────────────────────────────────────────────────────
# Self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from PIL import Image as PILImage

    print("── dataset.py self-test ────────────────────────────────")

    # Test CLAHE on a blank image
    img = PILImage.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
    clahe = CLAHEPreprocessor()
    enhanced = clahe(img)
    print(f"✓ CLAHE preprocessor: input {img.size} → output {enhanced.size}")

    # Test transforms
    tfm = get_transforms("train")
    tensor = tfm(img)
    print(f"✓ Train transform: output shape {tensor.shape}  dtype {tensor.dtype}")

    tfm = get_transforms("val")
    tensor = tfm(img)
    print(f"✓ Val transform  : output shape {tensor.shape}  dtype {tensor.dtype}")

    print("── Done ──")
