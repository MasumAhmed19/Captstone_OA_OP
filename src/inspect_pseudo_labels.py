"""
src/inspect_pseudo_labels.py — Quick visual sanity check for pseudo-label quality.

Loads pseudo-label JSON, samples images, and creates a labeled montage.

Usage:
    python src/inspect_pseudo_labels.py
    python src/inspect_pseudo_labels.py --num_samples 25 --seed 7
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize pseudo-labeled samples")
    parser.add_argument("--pseudo_labels", type=Path, default=Config.PSEUDO_LABELS_PATH)
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=Config.SEED)
    parser.add_argument(
        "--out",
        type=Path,
        default=Config.RESULTS_DIR / "phase3_multitask" / "pseudo_label_inspection.png",
    )
    return parser.parse_args()


def _load_labels(path: Path) -> Dict[str, Dict]:
    if not path.exists():
        raise FileNotFoundError(f"Pseudo-label JSON not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def _sample_items(entries: Dict[str, Dict], n: int, seed: int) -> List[Tuple[str, Dict]]:
    items = list(entries.items())
    if not items:
        return []
    random.seed(seed)
    n = min(n, len(items))
    return random.sample(items, n)


def _label_name(label: int) -> str:
    if label == 0:
        return "Normal"
    if label == 1:
        return "Osteoporosis"
    return f"Class {label}"


def visualize_pseudo_labels(args=None):
    if args is None:
        args = parse_args()

    entries = _load_labels(args.pseudo_labels)
    samples = _sample_items(entries, args.num_samples, args.seed)
    if not samples:
        print("No pseudo-label entries found.")
        return

    n = len(samples)
    cols = 5
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1:
        axes = list(axes)
    else:
        axes = axes.flatten()

    shown = 0
    for idx, (img_path, data) in enumerate(samples):
        ax = axes[idx]
        image = cv2.imread(img_path)
        if image is None:
            ax.set_title("Missing image")
            ax.axis("off")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        ax.imshow(image)

        label = _label_name(int(data.get("label", -1)))
        conf = float(data.get("confidence", 0.0))
        grade = data.get("koa_grade", "?")
        source = data.get("source", "unknown")

        ax.set_title(f"{label}\nConf={conf:.3f} | KL={grade}\n{source}", fontsize=9)
        ax.axis("off")
        shown += 1

    for j in range(n, len(axes)):
        axes[j].axis("off")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    plt.close(fig)

    print(f"Saved pseudo-label inspection montage: {args.out}")
    print(f"Displayed samples: {shown}/{n}")


def main():
    visualize_pseudo_labels(parse_args())


if __name__ == "__main__":
    main()
