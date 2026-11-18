"""
PyTorch Dataset Loaders for the Complete Official GTSRB Dataset.
Loads:
- Official Training Set: 39,209 images across 43 classes (PPM format)
- Official Final Test Set: 12,630 images with ground truth labels from GT-final_test.csv
- Converts PPM on-the-fly to RGB with standardized PyTorch tensor normalization
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import csv
from typing import Optional, Callable, Tuple, List, Dict, Any
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from ml.constants import NUM_CLASSES, GTSRB_CLASSES, CLASS_CATEGORIES, IMAGE_SIZE

def get_official_train_transforms(image_size: int = 48) -> transforms.Compose:
    """Data augmentation and normalization pipeline for official GTSRB training."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.3337, 0.3064, 0.3171], std=[0.2672, 0.2564, 0.2629])
    ])

def get_official_eval_transforms(image_size: int = 48) -> transforms.Compose:
    """Standardized evaluation transformation pipeline."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.3337, 0.3064, 0.3171], std=[0.2672, 0.2564, 0.2629])
    ])


class OfficialGTSRBDataset(Dataset):
    """
    Loads official GTSRB training or test split.
    """
    def __init__(
        self,
        base_dir: str = "dataset/gtsrb_official",
        split: str = "train",
        transform: Optional[Callable] = None
    ):
        self.base_dir = base_dir
        self.split = split
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []
        
        candidate_train_dirs = [
            os.path.join(base_dir, "GTSRB", "Final_Training", "Images"),
            os.path.join(base_dir, "Final_Training", "Images"),
            os.path.join(base_dir, "GTSRB", "Training"),
            os.path.join(base_dir, "Training")
        ]
        training_dir = None
        for cdir in candidate_train_dirs:
            if os.path.exists(cdir) and os.path.isdir(cdir):
                subdirs = [d for d in os.listdir(cdir) if os.path.isdir(os.path.join(cdir, d))]
                if len(subdirs) >= NUM_CLASSES:
                    training_dir = cdir
                    break
        if training_dir is None:
            training_dir = candidate_train_dirs[0]
            
        test_dir = os.path.join(base_dir, "GTSRB", "Final_Test", "Images")
        if not os.path.exists(test_dir):
            test_dir = os.path.join(base_dir, "Final_Test", "Images")
            
        test_csv = os.path.join(base_dir, "GT-final_test.csv")
        if not os.path.exists(test_csv):
            test_csv = os.path.join(base_dir, "GTSRB", "GT-final_test.csv")
            
        if split == "train":
            if not os.path.exists(training_dir):
                raise FileNotFoundError(f"GTSRB Training folder not found at {training_dir}")
                
            for cid in range(NUM_CLASSES):
                class_folder = os.path.join(training_dir, f"{cid:05d}")
                if os.path.exists(class_folder):
                    files = [f for f in os.listdir(class_folder) if f.lower().endswith(".ppm")]
                    for f in files:
                        self.samples.append((os.path.join(class_folder, f), cid))
                        
        elif split == "test":
            if not os.path.exists(test_dir):
                raise FileNotFoundError(f"GTSRB Test images folder not found at {test_dir}")
            if not os.path.exists(test_csv):
                raise FileNotFoundError(f"GTSRB Test ground truth CSV not found at {test_csv}")
                
            with open(test_csv, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter=";")
                for row in reader:
                    fname = row["Filename"]
                    cid = int(row["ClassId"])
                    full_path = os.path.join(test_dir, fname)
                    if os.path.exists(full_path):
                        self.samples.append((full_path, cid))
        else:
            raise ValueError(f"Unknown split: {split}. Choose 'train' or 'test'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            
        if self.transform:
            tensor = self.transform(rgb_img)
        else:
            tensor = transforms.ToTensor()(rgb_img)
            
        return tensor, label
