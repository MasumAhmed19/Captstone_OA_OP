import argparse
import random
import shutil
from pathlib import Path

def split_dataset(src_dir, dest_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    random.seed(seed)
    src = Path(src_dir)
    dest = Path(dest_dir)
    
    if not src.exists():
        print(f"Error: Source directory {src} does not exist.")
        return

    classes = [d.name for d in src.iterdir() if d.is_dir()]
    if not classes:
        print(f"Error: No class folders found in {src}.")
        return

    print(f"Found classes: {classes}")

    for cls in classes:
        print(f"\nProcessing class: {cls}")
        cls_dir = src / cls
        images = [f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in ('.png', '.jpg', '.jpeg')]
        
        if not images:
            print(f"  No images found in {cls_dir}")
            continue
            
        print(f"  Found {len(images)} images.")
        
        # Shuffle for random split
        random.shuffle(images)
        
        n_train = int(len(images) * train_ratio)
        n_val = int(len(images) * val_ratio)
        
        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]
        
        splits = {
            'train': train_imgs,
            'val': val_imgs,
            'test': test_imgs
        }
        
        for split_name, split_imgs in splits.items():
            split_cls_dir = dest / split_name / cls
            split_cls_dir.mkdir(parents=True, exist_ok=True)
            
            print(f"  Copying {len(split_imgs)} images to {split_cls_dir}...")
            for img in split_imgs:
                shutil.copy2(img, split_cls_dir / img.name)

    print("\n✅ Splitting complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split an image dataset into train/val/test sets.")
    parser.add_argument("--src", type=str, required=True, help="Source directory containing class folders")
    parser.add_argument("--dest", type=str, required=True, help="Destination directory for train/val/test splits")
    parser.add_argument("--train", type=float, default=0.7, help="Training set ratio (default: 0.7)")
    parser.add_argument("--val", type=float, default=0.15, help="Validation set ratio (default: 0.15)")
    parser.add_argument("--test", type=float, default=0.15, help="Test set ratio (default: 0.15)")
    
    args = parser.parse_args()
    
    # Ensure ratios roughly add up to 1.0 (allow small float deviation)
    if abs(args.train + args.val + args.test - 1.0) > 1e-5:
        print(f"Warning: Ratios train({args.train}) + val({args.val}) + test({args.test}) do not equal 1.0")
        
    split_dataset(args.src, args.dest, args.train, args.val, args.test)
