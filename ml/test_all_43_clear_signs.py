"""
Automated Test for All 43 GTSRB Classes Using Clear Images.
Tests individual canonical photographic sign images for all 43 classes.
Reports Top-1 prediction, Top-5 candidates, confidence, entropy, margin, and latency.
"""

import os
import sys
import json
import time
from typing import Dict, Any, List
from PIL import Image

# Ensure root in sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import torch
from ml.constants import NUM_CLASSES, GTSRB_CLASSES, CLASS_CATEGORIES
from ml.model import TrafficSignCNN, run_model_inference
from ml.dataset_official import OfficialGTSRBDataset

def test_all_43_clear_classes() -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"TESTING ALL 43 CLASSES ON CLEAR REAL GTSRB SAMPLES")
    print(f"=======================================================\n")

    device = torch.device("cpu")
    weights_path = "model_weights/active_model.pt"
    if not os.path.exists(weights_path):
        weights_path = "model_weights/baseline_gtsrb_cnn.pt"

    model = TrafficSignCNN(num_classes=NUM_CLASSES, embedding_dim=128).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()

    # Load canonical clear samples from train dataset (one per class)
    ds = OfficialGTSRBDataset(split="train")
    
    samples_per_class: Dict[int, str] = {}
    for path, cid in ds.samples:
        if cid not in samples_per_class:
            samples_per_class[cid] = path
        if len(samples_per_class) == NUM_CLASSES:
            break

    correct_count = 0
    results: List[Dict[str, Any]] = []

    for cid in range(NUM_CLASSES):
        img_path = samples_per_class.get(cid)
        if not img_path:
            continue

        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            t0 = time.time()
            pred = run_model_inference(model, rgb_img, device=device)
            latency_ms = round((time.time() - t0) * 1000, 2)

        is_correct = (pred["predicted_class_id"] == cid)
        if is_correct:
            correct_count += 1

        res = {
            "true_class_id": cid,
            "true_class_name": GTSRB_CLASSES[cid],
            "predicted_class_id": pred["predicted_class_id"],
            "predicted_class_name": pred["predicted_class_name"],
            "is_correct": is_correct,
            "confidence": pred["confidence"],
            "confidence_percentage": pred["confidence_percentage"],
            "entropy": pred["entropy"],
            "margin": pred["margin"],
            "latency_ms": latency_ms,
            "top5": pred["top5"][:3]
        }
        results.append(res)
        status_str = "PASS" if is_correct else "FAIL"
        print(f"Class {cid:2d} | [{status_str}] True: {GTSRB_CLASSES[cid]:<42} -> Pred: {pred['predicted_class_name']} ({pred['confidence_percentage']}%, margin={pred['margin']})")

    accuracy = round((correct_count / NUM_CLASSES) * 100, 2)
    print(f"\n=======================================================")
    print(f"CLEAR SAMPLES BENCHMARK RESULT: {correct_count}/{NUM_CLASSES} Correct ({accuracy}%)")
    print(f"=======================================================\n")

    summary = {
        "total_classes_tested": NUM_CLASSES,
        "correct_classes": correct_count,
        "accuracy_percentage": accuracy,
        "results": results
    }

    out_file = "model_weights/clear_43_classes_test.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Saved] Clear test results saved to {out_file}")
    return summary

if __name__ == "__main__":
    test_all_43_clear_classes()
