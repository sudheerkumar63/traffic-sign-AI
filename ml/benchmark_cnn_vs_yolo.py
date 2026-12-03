"""
Benchmark Evaluation Suite: TrafficSignCNN vs Ultralytics YOLO11n-cls.
Evaluates both models on the EXACT same official 12,630 GTSRB test images.
Computes:
- Top-1 and Top-5 Accuracy
- Macro and Weighted Precision, Recall, and F1-score
- Per-class metrics across all 43 classes
- 43x43 Confusion Matrix for both models
- Single-image CPU inference latency (ms/image)
- Model size (MB) and parameter count
- Saves results to model_weights/cnn_vs_yolo_benchmark.json
"""

import os
import sys
import csv
import json
import time
from typing import Dict, Any, List, Tuple
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Add .venv-yolo site-packages so Ultralytics is available in global python
venv_yolo_pkgs = os.path.join(BASE_DIR, ".venv-yolo", "Lib", "site-packages")
if os.path.exists(venv_yolo_pkgs) and venv_yolo_pkgs not in sys.path:
    sys.path.insert(1, venv_yolo_pkgs)

# Crucial for sandbox and Windows permissions: set YOLO_CONFIG_DIR
os.environ["YOLO_CONFIG_DIR"] = os.path.join(BASE_DIR, ".yolo_config")

from ml.constants import NUM_CLASSES, GTSRB_CLASSES
from ml.model import TrafficSignCNN
from ml.dataset_official import get_official_eval_transforms

TEST_CSV_PATH = os.path.join(BASE_DIR, "dataset", "gtsrb_official", "GT-final_test.csv")
TEST_IMG_DIR = os.path.join(BASE_DIR, "dataset", "gtsrb_official", "GTSRB", "Final_Test", "Images")
CNN_WEIGHTS = os.path.join(BASE_DIR, "model_weights", "active_model.pt")
YOLO_WEIGHTS = os.path.join(BASE_DIR, "model_weights", "yolo11n_gtsrb_best.pt")
OUTPUT_BENCHMARK = os.path.join(BASE_DIR, "model_weights", "cnn_vs_yolo_benchmark.json")

def load_official_test_samples() -> List[Tuple[str, int]]:
    """Loads all 12,630 test image paths and their ground truth class IDs."""
    if not os.path.exists(TEST_CSV_PATH):
        raise FileNotFoundError(f"Test CSV not found at: {TEST_CSV_PATH}")
    
    samples = []
    with open(TEST_CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            filename = row["Filename"]
            class_id = int(row["ClassId"])
            img_path = os.path.join(TEST_IMG_DIR, filename)
            if not os.path.exists(img_path):
                # Try fallback path without GTSRB/
                alt_path = os.path.join(BASE_DIR, "dataset", "gtsrb_official", "Final_Test", "Images", filename)
                if os.path.exists(alt_path):
                    img_path = alt_path
            samples.append((img_path, class_id))
    return samples

def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def benchmark_models():
    print("=" * 70)
    print("OFFICIAL BENCHMARK EVALUATION: TrafficSignCNN vs YOLO11n-cls")
    print(f"Test Images: 12,630 official unseen test samples")
    print("=" * 70)

    # 1. Load test samples
    samples = load_official_test_samples()
    num_samples = len(samples)
    print(f"Loaded {num_samples} test samples from {TEST_CSV_PATH}")
    y_true = np.array([cid for _, cid in samples])

    # 2. Benchmark TrafficSignCNN
    print("\n--- 1. Evaluating TrafficSignCNN ---")
    if not os.path.exists(CNN_WEIGHTS):
        raise FileNotFoundError(f"CNN weights not found: {CNN_WEIGHTS}")
    
    cnn_size_mb = os.path.getsize(CNN_WEIGHTS) / (1024 * 1024)
    cnn_model = TrafficSignCNN(num_classes=NUM_CLASSES, embedding_dim=128)
    cnn_model.load_state_dict(torch.load(CNN_WEIGHTS, map_location="cpu"))
    cnn_model.eval()
    cnn_params = count_parameters(cnn_model)
    print(f"TrafficSignCNN parameters: {cnn_params:,} | Size: {cnn_size_mb:.2f} MB")

    cnn_transform = get_official_eval_transforms(image_size=48)
    
    # Pre-load tensors or evaluate
    cnn_preds = []
    cnn_top5_hits = 0
    cnn_times = []

    # Warmup
    dummy = torch.randn(1, 3, 48, 48)
    for _ in range(50):
        with torch.no_grad():
            _ = cnn_model(dummy)

    print("Running TrafficSignCNN inference on 12,630 images...")
    t_cnn_start = time.time()
    for img_path, target_cid in samples:
        img_pil = Image.open(img_path).convert("RGB")
        tensor = cnn_transform(img_pil).unsqueeze(0)
        
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = cnn_model(tensor)
            probs = F.softmax(logits, dim=1)
        t1 = time.perf_counter()
        cnn_times.append((t1 - t0) * 1000.0)

        pred_cid = int(torch.argmax(logits, dim=1).item())
        cnn_preds.append(pred_cid)

        _, top5 = torch.topk(probs, k=5, dim=1)
        if target_cid in top5.cpu().numpy()[0]:
            cnn_top5_hits += 1

    total_cnn_wall_time = time.time() - t_cnn_start
    cnn_avg_latency_ms = float(np.mean(cnn_times))
    cnn_median_latency_ms = float(np.median(cnn_times))
    cnn_preds_np = np.array(cnn_preds)

    cnn_top1_acc = float(accuracy_score(y_true, cnn_preds_np))
    cnn_top5_acc = float(cnn_top5_hits / num_samples)
    cnn_prec_macro, cnn_rec_macro, cnn_f1_macro, _ = precision_recall_fscore_support(
        y_true, cnn_preds_np, average="macro", zero_division=0
    )
    cnn_prec_weight, cnn_rec_weight, cnn_f1_weight, _ = precision_recall_fscore_support(
        y_true, cnn_preds_np, average="weighted", zero_division=0
    )
    cnn_cm = confusion_matrix(y_true, cnn_preds_np, labels=list(range(43)))

    print(f"TrafficSignCNN Top-1 Accuracy: {cnn_top1_acc * 100:.2f}%")
    print(f"TrafficSignCNN Top-5 Accuracy: {cnn_top5_acc * 100:.2f}%")
    print(f"TrafficSignCNN Macro F1:      {cnn_f1_macro * 100:.2f}%")
    print(f"TrafficSignCNN Latency:       {cnn_avg_latency_ms:.2f} ms/image")

    # 3. Benchmark YOLO11n-cls
    print("\n--- 2. Evaluating Ultralytics YOLO11n-cls ---")
    yolo_weights_path = YOLO_WEIGHTS
    if not os.path.exists(yolo_weights_path):
        # Fallback to run weights if not yet copied
        alt_weights = os.path.join(BASE_DIR, "runs", "classify", "yolo11n_gtsrb", "weights", "best.pt")
        if os.path.exists(alt_weights):
            yolo_weights_path = alt_weights
        else:
            raise FileNotFoundError(f"YOLO weights not found: {yolo_weights_path}")

    yolo_size_mb = os.path.getsize(yolo_weights_path) / (1024 * 1024)
    from ultralytics import YOLO
    yolo_model = YOLO(yolo_weights_path)
    yolo_params = count_parameters(yolo_model.model)
    print(f"YOLO11n-cls parameters: {yolo_params:,} | Size: {yolo_size_mb:.2f} MB")

    # Warmup
    dummy_pil = Image.new("RGB", (64, 64), (128, 128, 128))
    for _ in range(20):
        _ = yolo_model.predict(dummy_pil, imgsz=64, device="cpu", verbose=False)

    yolo_preds = []
    yolo_top5_hits = 0
    yolo_times = []

    print("Running YOLO11n-cls inference on 12,630 images...")
    t_yolo_start = time.time()
    for img_path, target_cid in samples:
        img_pil = Image.open(img_path).convert("RGB")
        
        t0 = time.perf_counter()
        results = yolo_model.predict(img_pil, imgsz=64, device="cpu", verbose=False)
        t1 = time.perf_counter()
        yolo_times.append((t1 - t0) * 1000.0)

        pred_cid = int(results[0].probs.top1)
        top5_list = [int(idx) for idx in results[0].probs.top5]
        
        yolo_preds.append(pred_cid)
        if target_cid in top5_list:
            yolo_top5_hits += 1

    total_yolo_wall_time = time.time() - t_yolo_start
    yolo_avg_latency_ms = float(np.mean(yolo_times))
    yolo_median_latency_ms = float(np.median(yolo_times))
    yolo_preds_np = np.array(yolo_preds)

    yolo_top1_acc = float(accuracy_score(y_true, y_preds:=yolo_preds_np))
    yolo_top5_acc = float(yolo_top5_hits / num_samples)
    yolo_prec_macro, yolo_rec_macro, yolo_f1_macro, _ = precision_recall_fscore_support(
        y_true, yolo_preds_np, average="macro", zero_division=0
    )
    yolo_prec_weight, yolo_rec_weight, yolo_f1_weight, _ = precision_recall_fscore_support(
        y_true, yolo_preds_np, average="weighted", zero_division=0
    )
    yolo_cm = confusion_matrix(y_true, yolo_preds_np, labels=list(range(43)))

    print(f"YOLO11n-cls Top-1 Accuracy: {yolo_top1_acc * 100:.2f}%")
    print(f"YOLO11n-cls Top-5 Accuracy: {yolo_top5_acc * 100:.2f}%")
    print(f"YOLO11n-cls Macro F1:      {yolo_f1_macro * 100:.2f}%")
    print(f"YOLO11n-cls Latency:       {yolo_avg_latency_ms:.2f} ms/image")

    # 4. Per-Class Analysis
    per_class = {}
    for cid in range(43):
        mask = (y_true == cid)
        n_samples = int(np.sum(mask))
        if n_samples == 0:
            continue
        
        cnn_class_acc = float(np.sum((cnn_preds_np == cid) & mask) / n_samples)
        yolo_class_acc = float(np.sum((yolo_preds_np == cid) & mask) / n_samples)

        per_class[str(cid)] = {
            "name": GTSRB_CLASSES[cid],
            "samples": n_samples,
            "cnn_accuracy": round(cnn_class_acc, 4),
            "yolo_accuracy": round(yolo_class_acc, 4),
            "acc_diff": round(cnn_class_acc - yolo_class_acc, 4)
        }

    # 5. Compile Complete Benchmark
    benchmark_data = {
        "benchmark_metadata": {
            "dataset": "German Traffic Sign Recognition Benchmark (GTSRB) Official Test Set",
            "test_images_count": num_samples,
            "classes_count": 43,
            "hardware": "CPU (Intel/AMD x86_64, 12 Threads)",
            "date_evaluated": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "models_summary": {
            "TrafficSignCNN": {
                "architecture": "Custom Deep CNN (6 Conv2D, BatchNorm, Dropout, 3 FC)",
                "input_resolution": "48x48",
                "parameters": cnn_params,
                "model_size_mb": round(cnn_size_mb, 2),
                "top1_accuracy": round(cnn_top1_acc, 4),
                "top5_accuracy": round(cnn_top5_acc, 4),
                "macro_precision": round(float(cnn_prec_macro), 4),
                "macro_recall": round(float(cnn_rec_macro), 4),
                "macro_f1": round(float(cnn_f1_macro), 4),
                "weighted_precision": round(float(cnn_prec_weight), 4),
                "weighted_recall": round(float(cnn_rec_weight), 4),
                "weighted_f1": round(float(cnn_f1_weight), 4),
                "avg_latency_ms": round(cnn_avg_latency_ms, 2),
                "median_latency_ms": round(cnn_median_latency_ms, 2),
                "total_wall_time_s": round(total_cnn_wall_time, 2)
            },
            "YOLO11n_cls": {
                "architecture": "Ultralytics YOLO11n-cls (Nano Backbone + C3k2 + Conv + Pool)",
                "input_resolution": "64x64",
                "parameters": yolo_params,
                "model_size_mb": round(yolo_size_mb, 2),
                "top1_accuracy": round(yolo_top1_acc, 4),
                "top5_accuracy": round(yolo_top5_acc, 4),
                "macro_precision": round(float(yolo_prec_macro), 4),
                "macro_recall": round(float(yolo_rec_macro), 4),
                "macro_f1": round(float(yolo_f1_macro), 4),
                "weighted_precision": round(float(yolo_prec_weight), 4),
                "weighted_recall": round(float(yolo_rec_weight), 4),
                "weighted_f1": round(float(yolo_f1_weight), 4),
                "avg_latency_ms": round(yolo_avg_latency_ms, 2),
                "median_latency_ms": round(yolo_median_latency_ms, 2),
                "total_wall_time_s": round(total_yolo_wall_time, 2)
            }
        },
        "per_class_metrics": per_class,
        "confusion_matrices": {
            "TrafficSignCNN": cnn_cm.tolist(),
            "YOLO11n_cls": yolo_cm.tolist()
        }
    }

    with open(OUTPUT_BENCHMARK, "w") as f:
        json.dump(benchmark_data, f, indent=2)

    print(f"\n[BENCHMARK SAVED] Saved full comparison to {OUTPUT_BENCHMARK}")
    return benchmark_data

if __name__ == "__main__":
    benchmark_models()
