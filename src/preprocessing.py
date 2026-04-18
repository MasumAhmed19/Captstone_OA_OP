"""
src/preprocessing.py — Domain-aligned preprocessing for KOP and KOA images.

Creates preprocessed copies of both datasets with:
1. Knee-joint centered crop (heuristic localizer)
2. Fixed output resolution
3. CLAHE enhancement
4. Preserved split/class folder structure

Usage:
    python src/preprocessing.py
    python src/preprocessing.py --target_size 512 --roi_scale 0.6
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config


_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class KneeJointLocalizer:
    """Detects a robust knee center and standardizes image appearance."""

    def __init__(
        self,
        target_size: int = 512,
        roi_scale: float = 0.6,
        clip_limit: float = Config.CLAHE_CLIP_LIMIT,
        tile_grid: Tuple[int, int] = Config.CLAHE_TILE_GRID,
    ):
        self.target_size = int(target_size)
        self.roi_scale = float(roi_scale)
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)

    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    def find_knee_joint(self, image: np.ndarray) -> Tuple[int, int]:
        """Find a plausible knee center using edges + largest contour fallback."""
        gray = self._to_gray(image)
        enhanced = self.clahe.apply(gray)
        edges = cv2.Canny(enhanced, threshold1=50, threshold2=150)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        h, w = gray.shape[:2]
        fallback = (h // 2, w // 2)
        if not contours:
            return fallback

        largest = max(contours, key=cv2.contourArea)
        moments = cv2.moments(largest)
        if moments["m00"] == 0:
            return fallback

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        return cy, cx

    def crop_and_resize(self, image: np.ndarray, center_y: int, center_x: int) -> np.ndarray:
        """Crop square ROI around the center and resize to target dimensions."""
        h, w = image.shape[:2]
        side = max(32, int(min(h, w) * self.roi_scale))
        half = side // 2

        y1 = max(0, center_y - half)
        y2 = min(h, center_y + half)
        x1 = max(0, center_x - half)
        x2 = min(w, center_x + half)

        cropped = image[y1:y2, x1:x2]
        if cropped.size == 0:
            cropped = image

        return cv2.resize(cropped, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)

    def preprocess_image(self, input_path: Path, output_path: Path) -> bool:
        image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if image is None:
            return False

        center_y, center_x = self.find_knee_joint(image)
        roi = self.crop_and_resize(image, center_y, center_x)

        gray = self._to_gray(roi)
        enhanced = self.clahe.apply(gray)
        rgb_like = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        return bool(cv2.imwrite(str(output_path), rgb_like))


def _collect_images(root: Path) -> List[Path]:
    images: List[Path] = []
    for ext in _IMG_EXTS:
        images.extend(root.glob(f"**/*{ext}"))
        images.extend(root.glob(f"**/*{ext.upper()}"))
    return sorted(set(images))


def _run_dataset(localizer: KneeJointLocalizer, input_dir: Path, output_dir: Path) -> Dict[str, int]:
    if not input_dir.exists():
        return {"total": 0, "success": 0, "failed": 0}

    image_paths = _collect_images(input_dir)
    success = 0

    for img_path in tqdm(image_paths, desc=f"Preprocessing {input_dir.name}", leave=False):
        rel = img_path.relative_to(input_dir)
        save_path = output_dir / rel
        if localizer.preprocess_image(img_path, save_path):
            success += 1

    return {
        "total": len(image_paths),
        "success": success,
        "failed": len(image_paths) - success,
    }


def preprocess_all_datasets(target_size: int, roi_scale: float) -> Dict[str, Dict[str, int]]:
    localizer = KneeJointLocalizer(target_size=target_size, roi_scale=roi_scale)

    jobs = {
        "KOP": (Config.KOP_RAW, Config.KOP_PREPROCESSED),
        "KOA": (Config.KOA_RAW, Config.KOA_PREPROCESSED),
    }

    results: Dict[str, Dict[str, int]] = {}
    for name, (input_dir, output_dir) in jobs.items():
        print(f"\n[{name}] Input : {input_dir}")
        print(f"[{name}] Output: {output_dir}")
        output_dir.mkdir(parents=True, exist_ok=True)
        stats = _run_dataset(localizer, input_dir, output_dir)
        results[name] = stats
        print(
            f"[{name}] total={stats['total']:,} | "
            f"success={stats['success']:,} | failed={stats['failed']:,}"
        )

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess KOP/KOA into a shared visual domain")
    parser.add_argument("--target_size", type=int, default=Config.PREPROCESS_TARGET_SIZE)
    parser.add_argument("--roi_scale", type=float, default=Config.PREPROCESS_ROI_SCALE)
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 64)
    print("Domain-Aligned Preprocessing")
    print("=" * 64)
    print(f"Target size : {args.target_size}")
    print(f"ROI scale   : {args.roi_scale}")

    stats = preprocess_all_datasets(target_size=args.target_size, roi_scale=args.roi_scale)

    total = sum(v["total"] for v in stats.values())
    success = sum(v["success"] for v in stats.values())
    failed = sum(v["failed"] for v in stats.values())

    print("\n" + "-" * 64)
    print(f"Overall total={total:,} | success={success:,} | failed={failed:,}")
    print("-" * 64 + "\n")


if __name__ == "__main__":
    main()
