"""
Prepare YOLO GTSRB Classification Dataset from Official Training Images.
- Splits the official 39,209 training images into 80% train / 20% validation using stratified sampling.
- Saves images as JPEG into `dataset/yolo_gtsrb/train/{00..42}` and `dataset/yolo_gtsrb/val/{00..42}`.
- Zero-padded class folders ensure alphabetical sorting in Ultralytics matches class indices 0..42.
- Strictly keeps official 12,630 test images separate and untouched.
"""

import os
import sys
import json
import random
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "gtsrb_official", "GTSRB", "Final_Training", "Images")
OUTPUT_YOLO_DIR = os.path.join(BASE_DIR, "dataset", "yolo_gtsrb")

def convert_and_copy(args):
    src_path, dst_path = args
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with Image.open(src_path) as img:
        img_rgb = img.convert("RGB")
        img_rgb.save(dst_path, "JPEG", quality=95)

def prepare_yolo_dataset(val_ratio: float = 0.20, seed: int = 42):
    random.seed(seed)
    
    if not os.path.exists(SOURCE_TRAIN_DIR):
        raise FileNotFoundError(f"Source training directory not found: {SOURCE_TRAIN_DIR}")
        
    print(f"Preparing YOLO classification dataset...")
    print(f"Source: {SOURCE_TRAIN_DIR}")
    print(f"Destination: {OUTPUT_YOLO_DIR}")
    print(f"Split ratio: {1.0 - val_ratio:.0%} train, {val_ratio:.0%} val (Seed: {seed})")
    
    train_tasks = []
    val_tasks = []
    class_stats = {}
    
    # Iterate through all 43 classes
    for cid in range(43):
        class_folder = os.path.join(SOURCE_TRAIN_DIR, f"{cid:05d}")
        if not os.path.exists(class_folder):
            raise FileNotFoundError(f"Class folder not found: {class_folder}")
            
        ppm_files = sorted([f for f in os.listdir(class_folder) if f.lower().endswith(".ppm")])
        random.shuffle(ppm_files)
        
        n_total = len(ppm_files)
        n_val = int(round(n_total * val_ratio))
        n_train = n_total - n_val
        
        val_files = ppm_files[:n_val]
        train_files = ppm_files[n_val:]
        
        class_str = f"{cid:02d}"
        
        for f in train_files:
            src = os.path.join(class_folder, f)
            base_name = os.path.splitext(f)[0]
            dst = os.path.join(OUTPUT_YOLO_DIR, "train", class_str, f"{base_name}.jpg")
            train_tasks.append((src, dst))
            
        for f in val_files:
            src = os.path.join(class_folder, f)
            base_name = os.path.splitext(f)[0]
            dst = os.path.join(OUTPUT_YOLO_DIR, "val", class_str, f"{base_name}.jpg")
            val_tasks.append((src, dst))
            
        class_stats[class_str] = {
            "class_id": cid,
            "total": n_total,
            "train": n_train,
            "val": n_val
        }

    total_tasks = train_tasks + val_tasks
    print(f"Total images to process: {len(total_tasks)} ({len(train_tasks)} train, {len(val_tasks)} val)")
    
    # Process with ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(convert_and_copy, total_tasks))
        
    summary = {
        "dataset_name": "GTSRB_YOLO_Classification",
        "seed": seed,
        "val_ratio": val_ratio,
        "total_images": len(total_tasks),
        "train_images": len(train_tasks),
        "val_images": len(val_tasks),
        "num_classes": 43,
        "classes": class_stats
    }
    
    summary_path = os.path.join(OUTPUT_YOLO_DIR, "dataset_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"\n[SUCCESS] YOLO Dataset preparation completed!")
    print(f"Summary written to: {summary_path}")
    print(f"Train samples: {len(train_tasks)} across 43 classes")
    print(f"Val samples:   {len(val_tasks)} across 43 classes")

if __name__ == "__main__":
    prepare_yolo_dataset()
