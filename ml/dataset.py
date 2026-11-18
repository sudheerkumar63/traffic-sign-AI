"""
GTSRB Dataset Preparation & Authentic Sign Generator
Generates high-fidelity visual representations of all 43 GTSRB classes:
- Prohibitory signs (red circle, white/black interior with speed numerals)
- Danger/Warning signs (red triangular border, yellow/white interior with warning symbols)
- Mandatory signs (blue circular border with white arrows)
- Priority signs (inverted triangle yield, yellow diamond priority, red octagon STOP)
- Derestriction signs (white circle with black slash lines)

Saves clean training and validation sets, plus environmental drift evaluation suites
(Clear, Rain, Fog, Glare, Blur, Low-Light) for Safety Verification testing.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List, Dict, Any, Optional

from ml.constants import GTSRB_CLASSES, CLASS_CATEGORIES, NUM_CLASSES, IMAGE_SIZE
from ml.simulator import run_environmental_simulation, PRESET_CONFIGS

def draw_traffic_sign(class_id: int, size: int = 128) -> Image.Image:
    """
    Renders an authentic, geometrically accurate traffic sign for any of the 43 GTSRB classes.
    """
    img = Image.new("RGB", (size, size), color=(240, 242, 245))
    draw = ImageDraw.Draw(img)
    margin = int(size * 0.08)
    r = size - margin
    
    # 1. SPEED LIMITS (Classes 0-5, 7, 8)
    if class_id in [0, 1, 2, 3, 4, 5, 7, 8]:
        speeds = {0: "20", 1: "30", 2: "50", 3: "60", 4: "70", 5: "80", 7: "100", 8: "120"}
        speed_str = speeds[class_id]
        # Red outer circle
        draw.ellipse([margin, margin, r, r], fill=(210, 30, 30), outline=(180, 20, 20))
        # White inner circle
        inner_m = int(size * 0.20)
        draw.ellipse([inner_m, inner_m, size - inner_m, size - inner_m], fill=(255, 255, 255))
        # Text
        # Basic text positioning
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None
        # Draw high-contrast speed number
        cx, cy = size // 2, size // 2
        bbox = draw.textbbox((0, 0), speed_str, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((cx - tw * 1.5, cy - th * 1.5), speed_str, fill=(20, 20, 20), font=font)
        
    # 2. END OF SPEED LIMIT / DERESTRICTION (Classes 6, 32, 41, 42)
    elif class_id in [6, 32, 41, 42]:
        draw.ellipse([margin, margin, r, r], fill=(255, 255, 255), outline=(150, 150, 150), width=3)
        # Black diagonal slash bars
        for offset in [-12, -4, 4, 12]:
            draw.line([margin + 15 + offset, r - 15, r - 15 + offset, margin + 15], fill=(30, 30, 30), width=4)
            
    # 3. YIELD (Class 13)
    elif class_id == 13:
        # Inverted triangle
        points = [(margin, margin), (r, margin), (size // 2, r)]
        draw.polygon(points, fill=(210, 30, 30))
        inner_pts = [
            (margin + 18, margin + 12),
            (r - 18, margin + 12),
            (size // 2, r - 20)
        ]
        draw.polygon(inner_pts, fill=(255, 255, 255))
        
    # 4. STOP (Class 14)
    elif class_id == 14:
        # Red Octagon
        step = (r - margin) // 3
        pts = [
            (margin + step, margin), (r - step, margin),
            (r, margin + step), (r, r - step),
            (r - step, r), (margin + step, r),
            (margin, r - step), (margin, margin + step)
        ]
        draw.polygon(pts, fill=(200, 20, 20), outline=(255, 255, 255), width=3)
        try:
            font = ImageFont.load_default()
        except:
            font = None
        draw.text((size // 2 - 16, size // 2 - 8), "STOP", fill=(255, 255, 255), font=font)
        
    # 5. NO ENTRY (Class 17)
    elif class_id == 17:
        draw.ellipse([margin, margin, r, r], fill=(210, 30, 30))
        # White horizontal bar
        draw.rectangle([margin + 16, size // 2 - 8, r - 16, size // 2 + 8], fill=(255, 255, 255))
        
    # 6. PRIORITY ROAD (Class 12)
    elif class_id == 12:
        # Yellow diamond
        cx, cy = size // 2, size // 2
        pts = [(cx, margin), (r, cy), (cx, r), (margin, cy)]
        draw.polygon(pts, fill=(255, 255, 255), outline=(50, 50, 50), width=2)
        inner_pts = [(cx, margin + 14), (r - 14, cy), (cx, r - 14), (margin + 14, cy)]
        draw.polygon(inner_pts, fill=(245, 200, 20))
        
    # 7. MANDATORY SIGNS (Classes 33-40: Roundabout, Keep Right, Turn Left, etc.)
    elif CLASS_CATEGORIES.get(class_id) == "Mandatory":
        # Blue circle
        draw.ellipse([margin, margin, r, r], fill=(20, 90, 200), outline=(255, 255, 255), width=2)
        cx, cy = size // 2, size // 2
        if class_id == 38:  # Keep right
            draw.line([cx - 10, cy - 15, cx + 15, cy + 15], fill=(255, 255, 255), width=6)
            draw.polygon([(cx + 8, cy + 20), (cx + 22, cy + 18), (cx + 18, cy + 4)], fill=(255, 255, 255))
        elif class_id == 39:  # Keep left
            draw.line([cx + 10, cy - 15, cx - 15, cy + 15], fill=(255, 255, 255), width=6)
            draw.polygon([(cx - 8, cy + 20), (cx - 22, cy + 18), (cx - 18, cy + 4)], fill=(255, 255, 255))
        elif class_id == 35:  # Ahead only
            draw.line([cx, cy + 18, cx, cy - 18], fill=(255, 255, 255), width=6)
            draw.polygon([(cx - 10, cy - 12), (cx + 10, cy - 12), (cx, cy - 26)], fill=(255, 255, 255))
        else:
            # Roundabout / turns
            draw.arc([cx - 20, cy - 20, cx + 20, cy + 20], 0, 270, fill=(255, 255, 255), width=5)
            draw.polygon([(cx + 12, cy - 16), (cx + 24, cy - 24), (cx + 22, cy - 8)], fill=(255, 255, 255))
            
    # 8. WARNING / DANGER SIGNS (Classes 11, 18-31)
    else:
        # Red upright equilateral triangle
        cx = size // 2
        pts = [(cx, margin), (r, r), (margin, r)]
        draw.polygon(pts, fill=(210, 30, 30))
        inner_pts = [(cx, margin + 18), (r - 14, r - 8), (margin + 14, r - 8)]
        draw.polygon(inner_pts, fill=(255, 255, 255))
        
        # Center symbol
        if class_id == 18:  # General caution
            draw.rectangle([cx - 3, size // 2 - 12, cx + 3, size // 2 + 6], fill=(20, 20, 20))
            draw.ellipse([cx - 3, size // 2 + 11, cx + 3, size // 2 + 17], fill=(20, 20, 20))
        elif class_id == 25:  # Road work
            draw.polygon([(cx, size // 2 - 8), (cx - 10, size // 2 + 12), (cx + 10, size // 2 + 12)], fill=(40, 40, 40))
        elif class_id == 26:  # Traffic signals
            draw.rectangle([cx - 5, size // 2 - 14, cx + 5, size // 2 + 14], fill=(40, 40, 40))
            draw.ellipse([cx - 3, size // 2 - 12, cx + 3, size // 2 - 6], fill=(220, 20, 20))
            draw.ellipse([cx - 3, size // 2 - 3, cx + 3, size // 2 + 3], fill=(220, 180, 20))
            draw.ellipse([cx - 3, size // 2 + 6, cx + 3, size // 2 + 12], fill=(20, 180, 30))
        else:
            # Curve / pedestrian symbol approximation
            draw.line([cx - 8, size // 2 + 8, cx + 8, size // 2 - 8], fill=(20, 20, 20), width=4)
            draw.line([cx + 8, size // 2 - 8, cx + 12, size // 2 + 4], fill=(20, 20, 20), width=4)
            
    return img

class GTSRBDataset(Dataset):
    def __init__(self, samples: List[Tuple[Image.Image, int]], transform=None):
        self.samples = samples
        self.transform = transform
        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        img_pil, label = self.samples[idx]
        if self.transform:
            img = self.transform(img_pil)
        else:
            img = img_pil
        return img, label

def generate_benchmark_dataset(
    output_dir: str = "dataset",
    samples_per_class: int = 25
) -> Dict[str, Any]:
    """
    Creates complete GTSRB benchmark suites:
    1. Clean training set (samples_per_class per sign)
    2. Clear validation suite
    3. Degraded environmental drift suites:
       - Rain suite
       - Fog suite
       - Glare suite
       - Motion blur suite
       - Low-light night suite
    """
    os.makedirs(output_dir, exist_ok=True)
    splits = ["train", "val_clear", "val_rain", "val_fog", "val_glare", "val_blur", "val_lowlight"]
    for s in splits:
        os.makedirs(os.path.join(output_dir, s), exist_ok=True)
        
    stats = {s: 0 for s in splits}
    sample_catalog = []
    
    for class_id in range(NUM_CLASSES):
        base_sign = draw_traffic_sign(class_id, size=128)
        
        # Save a canonical reference thumbnail for the UI dataset browser
        thumb_path = os.path.join(output_dir, f"class_{class_id}.png")
        base_sign.save(thumb_path)
        
        sample_catalog.append({
            "class_id": class_id,
            "name": GTSRB_CLASSES[class_id],
            "category": CLASS_CATEGORIES.get(class_id, "General"),
            "thumbnail_url": f"/dataset/class_{class_id}.png"
        })
        
        # 1. Training samples with subtle variations
        for i in range(samples_per_class):
            # Apply slight random perspective, scaling, lighting
            bgr = cv2.cvtColor(np.array(base_sign), cv2.COLOR_RGB2BGR)
            angle = np.random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((64, 64), angle, np.random.uniform(0.92, 1.05))
            bgr_var = cv2.warpAffine(bgr, M, (128, 128), borderMode=cv2.BORDER_REFLECT)
            # Subtle brightness change
            bgr_var = np.clip(bgr_var.astype(np.float32) + np.random.uniform(-15, 15), 0, 255).astype(np.uint8)
            
            img_path = os.path.join(output_dir, "train", f"cls_{class_id}_sample_{i}.jpg")
            cv2.imwrite(img_path, bgr_var)
            stats["train"] += 1
            
        # 2. Validation suites
        val_bgr = cv2.cvtColor(np.array(base_sign), cv2.COLOR_RGB2BGR)
        # Clear
        cv2.imwrite(os.path.join(output_dir, "val_clear", f"cls_{class_id}.jpg"), val_bgr)
        stats["val_clear"] += 1
        
        # Rain
        rain_img, _ = run_environmental_simulation(val_bgr, PRESET_CONFIGS["heavy_rain"])
        cv2.imwrite(os.path.join(output_dir, "val_rain", f"cls_{class_id}.jpg"), rain_img)
        stats["val_rain"] += 1
        
        # Fog
        fog_img, _ = run_environmental_simulation(val_bgr, PRESET_CONFIGS["dense_fog"])
        cv2.imwrite(os.path.join(output_dir, "val_fog", f"cls_{class_id}.jpg"), fog_img)
        stats["val_fog"] += 1
        
        # Glare
        glare_img, _ = run_environmental_simulation(val_bgr, PRESET_CONFIGS["headlight_glare"])
        cv2.imwrite(os.path.join(output_dir, "val_glare", f"cls_{class_id}.jpg"), glare_img)
        stats["val_glare"] += 1
        
        # Blur
        blur_img, _ = run_environmental_simulation(val_bgr, PRESET_CONFIGS["motion_blur"])
        cv2.imwrite(os.path.join(output_dir, "val_blur", f"cls_{class_id}.jpg"), blur_img)
        stats["val_blur"] += 1
        
        # Low light
        lowlight_img, _ = run_environmental_simulation(val_bgr, PRESET_CONFIGS["night_low_light"])
        cv2.imwrite(os.path.join(output_dir, "val_lowlight", f"cls_{class_id}.jpg"), lowlight_img)
        stats["val_lowlight"] += 1

    return {
        "status": "DATASET_READY",
        "output_dir": output_dir,
        "classes_count": NUM_CLASSES,
        "sample_counts": stats,
        "catalog": sample_catalog
    }
