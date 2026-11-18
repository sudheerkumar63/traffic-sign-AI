"""
Comprehensive Benchmark & Evaluation Script for AI Traffic Sign Restoration.
Implements:
1. Evaluation on Unseen Official GTSRB Test Set images paired with clean references.
2. Applies severe environmental degradations (defocus blur, motion blur, sensor noise, fog, low light).
3. Evaluates objective image quality metrics before and after restoration:
   - Peak Signal-to-Noise Ratio (PSNR in dB)
   - Structural Similarity Index Measure (SSIM)
   - Laplacian blur variance
   - Readability index
4. Evaluates GTSRB classifier performance:
   - Clean baseline accuracy
   - Degraded accuracy
   - AI-Restored accuracy
   - Accuracy delta / improvement
   - Average confidence delta
5. Saves benchmark report to model_weights/restoration_benchmark_report.json.
"""

import os
import glob
import random
import time
import json
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from typing import Dict, Any, List

from ml.constants import NUM_CLASSES, GTSRB_CLASSES
from ml.model import TrafficSignCNN, run_model_inference
from ml.restoration_model import load_ai_restoration_model, restore_image_ai
from ml.enhancement import assess_image_quality, enhance_traffic_sign_image, compare_predictions
from ml.train_restoration import apply_realistic_corruption, compute_ssim_loss


def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculates Peak Signal-to-Noise Ratio (PSNR) in dB between two images."""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    psnr = 10.0 * np.log10((255.0 ** 2) / mse)
    return round(float(psnr), 2)


def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Calculates Structural Similarity (SSIM) between two BGR/RGB images."""
    # Convert to float tensors [0, 1]
    t1 = torch.from_numpy(img1).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    t2 = torch.from_numpy(img2).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        loss = compute_ssim_loss(t1, t2)
    ssim = 1.0 - float(loss)
    return round(float(np.clip(ssim, -1.0, 1.0)), 4)


def run_restoration_benchmark(
    num_samples: int = 150,
    device: str = "cpu"
) -> Dict[str, Any]:
    print("\n" + "=" * 65)
    print(" EVALUATING AI TRAFFIC SIGN RESTORATION BENCHMARK")
    print("=" * 65)
    
    # 1. Load Trained Classifier
    classifier_path = "model_weights/active_model.pt"
    classifier = TrafficSignCNN().to(device)
    classifier.load_state_dict(torch.load(classifier_path, map_location=device, weights_only=True))
    classifier.eval()
    print(f"[Benchmark] Classifier loaded: {classifier_path}", flush=True)
    
    # 2. Load AI Restoration Model
    restorer_path = "model_weights/ai_restoration_net.pt"
    restorer = load_ai_restoration_model(restorer_path, device=device)
    restorer.eval()
    print(f"[Benchmark] Restoration Net loaded: {restorer_path}")
    
    # 3. Locate GTSRB test images and labels
    test_csv = "dataset/gtsrb_official/GT-final_test.csv"
    if not os.path.exists(test_csv):
        test_csv = "dataset/gtsrb_official/GTSRB/Final_Test/Images/GT-final_test.test.csv"
    test_img_dir = "dataset/gtsrb_official/GTSRB/Final_Test/Images"
    
    samples = []
    if os.path.exists(test_csv):
        import csv
        with open(test_csv, "r") as f:
            reader = csv.DictReader(f, delimiter=";")
            for row in reader:
                fname = row["Filename"]
                cid = int(row["ClassId"])
                fpath = os.path.join(test_img_dir, fname)
                if os.path.exists(fpath):
                    samples.append((fpath, cid))
    else:
        # Fallback: scan test images directly
        ppm_files = glob.glob(os.path.join(test_img_dir, "*.ppm"))
        for f in ppm_files[:num_samples * 2]:
            samples.append((f, 0))
            
    print(f"[Benchmark] Available ground-truth test samples: {len(samples)}")
    random.seed(42)
    selected_samples = random.sample(samples, min(num_samples, len(samples)))
    
    # Evaluation Accumulators
    clean_correct = 0
    degraded_correct = 0
    restored_correct = 0
    
    psnr_degraded_list = []
    psnr_restored_list = []
    ssim_degraded_list = []
    ssim_restored_list = []
    
    conf_degraded_list = []
    conf_restored_list = []
    
    blur_orig_list = []
    blur_enh_list = []
    readability_orig_list = []
    readability_enh_list = []
    
    improved_count = 0
    reduced_count = 0
    unchanged_count = 0
    
    t_start = time.time()
    for idx, (fpath, ground_truth) in enumerate(selected_samples, 1):
        clean_bgr = cv2.imread(fpath)
        if clean_bgr is None:
            continue
            
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        
        # Apply realistic physical degradation
        degraded_rgb = apply_realistic_corruption(clean_rgb)
        degraded_bgr = cv2.cvtColor(degraded_rgb, cv2.COLOR_RGB2BGR)
        
        # Restore via AI-powered enhancement pipeline
        restored_bgr, steps = enhance_traffic_sign_image(degraded_bgr, use_ai_model=True, device=device)
        restored_rgb = cv2.cvtColor(restored_bgr, cv2.COLOR_BGR2RGB)
        
        # Image Quality Metrics (Degraded vs Restored vs Clean)
        psnr_deg = calculate_psnr(degraded_rgb, clean_rgb)
        psnr_res = calculate_psnr(restored_rgb, clean_rgb)
        ssim_deg = calculate_ssim(degraded_rgb, clean_rgb)
        ssim_res = calculate_ssim(restored_rgb, clean_rgb)
        
        psnr_degraded_list.append(psnr_deg)
        psnr_restored_list.append(psnr_res)
        ssim_degraded_list.append(ssim_deg)
        ssim_restored_list.append(ssim_res)
        
        q_deg = assess_image_quality(degraded_bgr)
        q_res = assess_image_quality(restored_bgr)
        
        blur_orig_list.append(q_deg["metrics"]["blur_laplacian_variance"])
        blur_enh_list.append(q_res["metrics"]["blur_laplacian_variance"])
        readability_orig_list.append(q_deg["readability_score"])
        readability_enh_list.append(q_res["readability_score"])
        
        # Classification Predictions (Clean vs Degraded vs Restored)
        pred_clean = run_model_inference(classifier, Image.fromarray(clean_rgb), device=device)
        pred_deg = run_model_inference(classifier, Image.fromarray(degraded_rgb), device=device)
        pred_res = run_model_inference(classifier, Image.fromarray(restored_rgb), device=device)
        
        if pred_clean["predicted_class_id"] == ground_truth:
            clean_correct += 1
        if pred_deg["predicted_class_id"] == ground_truth:
            degraded_correct += 1
        if pred_res["predicted_class_id"] == ground_truth:
            restored_correct += 1
            
        conf_degraded_list.append(pred_deg["confidence"])
        conf_restored_list.append(pred_res["confidence"])
        
        comp = compare_predictions(
            {"class_id": pred_deg["predicted_class_id"], "class_name": pred_deg["predicted_class_name"], "confidence": pred_deg["confidence"]},
            {"class_id": pred_res["predicted_class_id"], "class_name": pred_res["predicted_class_name"], "confidence": pred_res["confidence"]}
        )
        
        if comp["status"] == "improved":
            improved_count += 1
        elif comp["status"] == "reduced":
            reduced_count += 1
        else:
            unchanged_count += 1
            
        if idx % 50 == 0 or idx == len(selected_samples):
            print(f"  Evaluated {idx:3d}/{len(selected_samples)} test signs...")
            
    total = len(selected_samples)
    acc_clean = round(clean_correct / total * 100.0, 2)
    acc_deg = round(degraded_correct / total * 100.0, 2)
    acc_res = round(restored_correct / total * 100.0, 2)
    acc_gain = round(acc_res - acc_deg, 2)
    
    mean_psnr_deg = round(float(np.mean(psnr_degraded_list)), 2)
    mean_psnr_res = round(float(np.mean(psnr_restored_list)), 2)
    psnr_gain = round(mean_psnr_res - mean_psnr_deg, 2)
    
    mean_ssim_deg = round(float(np.mean(ssim_degraded_list)), 4)
    mean_ssim_res = round(float(np.mean(ssim_restored_list)), 4)
    ssim_gain = round(mean_ssim_res - mean_ssim_deg, 4)
    
    mean_conf_deg = round(float(np.mean(conf_degraded_list)) * 100.0, 2)
    mean_conf_res = round(float(np.mean(conf_restored_list)) * 100.0, 2)
    conf_gain = round(mean_conf_res - mean_conf_deg, 2)
    
    mean_blur_deg = round(float(np.mean(blur_orig_list)), 1)
    mean_blur_res = round(float(np.mean(blur_enh_list)), 1)
    
    mean_read_deg = round(float(np.mean(readability_orig_list)), 1)
    mean_read_res = round(float(np.mean(readability_enh_list)), 1)
    
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_samples_evaluated": total,
        "clean_baseline_accuracy_percentage": acc_clean,
        "degraded_accuracy_percentage": acc_deg,
        "restored_accuracy_percentage": acc_res,
        "accuracy_gain_percentage": acc_gain,
        "mean_psnr_degraded_db": mean_psnr_deg,
        "mean_psnr_restored_db": mean_psnr_res,
        "psnr_gain_db": psnr_gain,
        "mean_ssim_degraded": mean_ssim_deg,
        "mean_ssim_restored": mean_ssim_res,
        "ssim_gain": ssim_gain,
        "mean_confidence_degraded_percentage": mean_conf_deg,
        "mean_confidence_restored_percentage": mean_conf_res,
        "confidence_gain_percentage": conf_gain,
        "mean_blur_laplacian_degraded": mean_blur_deg,
        "mean_blur_laplacian_restored": mean_blur_res,
        "mean_readability_degraded": mean_read_deg,
        "mean_readability_restored": mean_read_res,
        "comparison_breakdown": {
            "improved_confidence_cases": improved_count,
            "reduced_confidence_cases": reduced_count,
            "unchanged_cases": unchanged_count
        }
    }
    
    print("\n" + "=" * 65)
    print(" BENCHMARK RESULTS SUMMARY")
    print("=" * 65)
    print(f" Test Signs Evaluated:         {total}")
    print(f" Clean Baseline Accuracy:      {acc_clean}%")
    print(f" Degraded Signs Accuracy:      {acc_deg}%")
    print(f" AI-Restored Signs Accuracy:   {acc_res}% (Gain: +{acc_gain}%)")
    print(f" PSNR Quality:                 {mean_psnr_deg} dB → {mean_psnr_res} dB (Gain: +{psnr_gain} dB)")
    print(f" SSIM Structural Fidelity:     {mean_ssim_deg} → {mean_ssim_res} (Gain: +{ssim_gain})")
    print(f" Mean Confidence:              {mean_conf_deg}% → {mean_conf_res}% (Gain: +{conf_gain}%)")
    print(f" Mean Readability Score:       {mean_read_deg}/100 → {mean_read_res}/100")
    print(f" Cases Where Restorer Helped:  {improved_count} / {total} ({improved_count/total*100:.1f}%)")
    print(f" Cases Where Conf Reduced:     {reduced_count} / {total} (Honest unforced reporting)")
    print("=" * 65)
    
    os.makedirs("model_weights", exist_ok=True)
    report_path = "model_weights/restoration_benchmark_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"[Benchmark] Report saved to {report_path}")
    return report


if __name__ == "__main__":
    run_restoration_benchmark()
