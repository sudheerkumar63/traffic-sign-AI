"""
Environmental Robustness Evaluation: TrafficSignCNN vs Ultralytics YOLO11n-cls.
Evaluates both models across:
1. The 6 existing environmental suites (dataset/val_clear, val_rain, val_fog, val_glare, val_blur, val_lowlight).
2. Realistic photographic corruption suites on real GTSRB test images (Clean, Defocus Blur, Motion Blur, Fog/Haze, Low-Light, Sensor Noise).
Saves results to model_weights/environmental_robustness_benchmark.json.
"""

import os
import sys
import glob
import json
import random
from typing import Dict, Any, List
import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Add .venv-yolo site-packages so Ultralytics is available
venv_yolo_pkgs = os.path.join(BASE_DIR, ".venv-yolo", "Lib", "site-packages")
if os.path.exists(venv_yolo_pkgs) and venv_yolo_pkgs not in sys.path:
    sys.path.insert(1, venv_yolo_pkgs)

os.environ["YOLO_CONFIG_DIR"] = os.path.join(BASE_DIR, ".yolo_config")

from ml.constants import NUM_CLASSES, GTSRB_CLASSES
from ml.model import TrafficSignCNN
from ml.dataset_official import get_official_eval_transforms
from ml.benchmark_cnn_vs_yolo import load_official_test_samples

CNN_WEIGHTS = os.path.join(BASE_DIR, "model_weights", "active_model.pt")
YOLO_WEIGHTS = os.path.join(BASE_DIR, "model_weights", "yolo11n_gtsrb_best.pt")
OUTPUT_JSON = os.path.join(BASE_DIR, "model_weights", "environmental_robustness_benchmark.json")

def apply_specific_corruption(rgb_np: np.ndarray, ctype: str) -> np.ndarray:
    """Applies specific realistic degradation."""
    img = rgb_np.astype(np.float32) / 255.0
    h, w, _ = img.shape
    
    if ctype == "clean":
        return rgb_np
    elif ctype == "defocus_blur":
        corrupted = cv2.GaussianBlur(img, (7, 7), 2.5)
    elif ctype == "motion_blur":
        ksize = 7
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        for i in range(ksize):
            kernel[i, i] = 1.0 / ksize
        corrupted = cv2.filter2D(img, -1, kernel)
    elif ctype == "fog":
        A = 0.85
        t = 0.50
        corrupted = img * t + A * (1.0 - t)
    elif ctype == "low_light":
        gamma = 2.5
        scale = 0.45
        corrupted = (img ** gamma) * scale
    elif ctype == "sensor_noise":
        noise = np.random.normal(0, 0.08, img.shape).astype(np.float32)
        corrupted = img + noise
    else:
        corrupted = img
        
    corrupted = np.clip(corrupted * 255.0, 0.0, 255.0).astype(np.uint8)
    return corrupted

def evaluate_environmental():
    print("=" * 70)
    print("ENVIRONMENTAL ROBUSTNESS EVALUATION: TrafficSignCNN vs YOLO11n-cls")
    print("=" * 70)

    # 1. Load models
    cnn_model = TrafficSignCNN(num_classes=NUM_CLASSES, embedding_dim=128)
    cnn_model.load_state_dict(torch.load(CNN_WEIGHTS, map_location="cpu"))
    cnn_model.eval()
    cnn_transform = get_official_eval_transforms(image_size=48)

    from ultralytics import YOLO
    if not os.path.exists(YOLO_WEIGHTS):
        alt_weights = os.path.join(BASE_DIR, "runs", "classify", "yolo11n_gtsrb", "weights", "best.pt")
        if os.path.exists(alt_weights):
            YOLO_WEIGHTS_PATH = alt_weights
        else:
            raise FileNotFoundError(f"YOLO weights not found: {YOLO_WEIGHTS}")
    else:
        YOLO_WEIGHTS_PATH = YOLO_WEIGHTS
        
    yolo_model = YOLO(YOLO_WEIGHTS_PATH)

    # PART A: Existing 6 environmental folders (val_clear, val_rain, val_fog, val_glare, val_blur, val_lowlight)
    env_suites = ["val_clear", "val_rain", "val_fog", "val_glare", "val_blur", "val_lowlight"]
    suite_results = {}

    print("\n--- Part A: Evaluating Existing Environmental Test Folders (43 synthetic images each) ---")
    for suite in env_suites:
        suite_dir = os.path.join(BASE_DIR, "dataset", suite)
        if not os.path.exists(suite_dir):
            print(f"Warning: {suite_dir} not found. Skipping.")
            continue

        cnn_correct = 0
        yolo_correct = 0
        total_suite = 0

        for cid in range(43):
            img_path = os.path.join(suite_dir, f"cls_{cid}.jpg")
            if not os.path.exists(img_path):
                continue

            total_suite += 1
            pil_img = Image.open(img_path).convert("RGB")

            # CNN
            tensor = cnn_transform(pil_img).unsqueeze(0)
            with torch.no_grad():
                logits = cnn_model(tensor)
                cnn_pred = int(torch.argmax(logits, dim=1).item())
            if cnn_pred == cid:
                cnn_correct += 1

            # YOLO
            results = yolo_model.predict(pil_img, imgsz=64, device="cpu", verbose=False)
            yolo_pred = int(results[0].probs.top1)
            if yolo_pred == cid:
                yolo_correct += 1

        cnn_acc = float(cnn_correct / total_suite) if total_suite > 0 else 0.0
        yolo_acc = float(yolo_correct / total_suite) if total_suite > 0 else 0.0

        suite_results[suite] = {
            "total_images": total_suite,
            "cnn_correct": cnn_correct,
            "cnn_accuracy": round(cnn_acc, 4),
            "yolo_correct": yolo_correct,
            "yolo_accuracy": round(yolo_acc, 4)
        }
        print(f"[{suite:14s}] CNN: {cnn_correct}/{total_suite} ({cnn_acc*100:5.1f}%) | YOLO: {yolo_correct}/{total_suite} ({yolo_acc*100:5.1f}%)")

    # PART B: Realistic Photographic GTSRB Corruptions
    print("\n--- Part B: Evaluating Realistic Degradations on Real GTSRB Test Images ---")
    test_samples = load_official_test_samples()
    # Sample 500 images reproducibly across classes
    random.seed(42)
    np.random.seed(42)
    sample_size = min(600, len(test_samples))
    sampled_indices = random.sample(range(len(test_samples)), sample_size)
    eval_subset = [test_samples[i] for i in sampled_indices]

    corruption_types = ["clean", "defocus_blur", "motion_blur", "fog", "low_light", "sensor_noise"]
    realistic_results = {}

    for ctype in corruption_types:
        cnn_corr = 0
        yolo_corr = 0
        
        for img_path, target_cid in eval_subset:
            orig_pil = Image.open(img_path).convert("RGB")
            orig_np = np.array(orig_pil)
            corr_np = apply_specific_corruption(orig_np, ctype)
            corr_pil = Image.fromarray(corr_np)

            # CNN
            tensor = cnn_transform(corr_pil).unsqueeze(0)
            with torch.no_grad():
                logits = cnn_model(tensor)
                cnn_pred = int(torch.argmax(logits, dim=1).item())
            if cnn_pred == target_cid:
                cnn_corr += 1

            # YOLO
            results = yolo_model.predict(corr_pil, imgsz=64, device="cpu", verbose=False)
            yolo_pred = int(results[0].probs.top1)
            if yolo_pred == target_cid:
                yolo_corr += 1

        cnn_acc = float(cnn_corr / sample_size)
        yolo_acc = float(yolo_corr / sample_size)

        realistic_results[ctype] = {
            "sample_size": sample_size,
            "cnn_accuracy": round(cnn_acc, 4),
            "yolo_accuracy": round(yolo_acc, 4),
            "accuracy_retention_cnn": round(cnn_acc / (realistic_results.get("clean", {}).get("cnn_accuracy", cnn_acc) or 1.0), 4),
            "accuracy_retention_yolo": round(yolo_acc / (realistic_results.get("clean", {}).get("yolo_accuracy", yolo_acc) or 1.0), 4)
        }
        print(f"[{ctype:14s}] CNN: {cnn_corr}/{sample_size} ({cnn_acc*100:5.1f}%) | YOLO: {yolo_corr}/{sample_size} ({yolo_acc*100:5.1f}%)")

    # Combine into output
    output_data = {
        "metadata": {
            "description": "Environmental Robustness & Degradation Benchmark",
            "device": "CPU"
        },
        "synthetic_environmental_suites": suite_results,
        "realistic_photographic_degradations": realistic_results
    }

    with open(OUTPUT_JSON, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\n[SAVED] Environmental benchmark saved to {OUTPUT_JSON}")

if __name__ == "__main__":
    evaluate_environmental()
