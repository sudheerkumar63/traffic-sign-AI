import cv2
import torch
import numpy as np
import random
import csv
import os
from PIL import Image

from ml.model import TrafficSignCNN, run_model_inference
from ml.restoration_model import load_ai_restoration_model, restore_image_ai
from ml.enhancement import assess_image_quality, enhance_traffic_sign_image, compare_predictions

def test_pipeline():
    classifier = TrafficSignCNN()
    classifier.load_state_dict(torch.load("model_weights/active_model.pt", map_location="cpu", weights_only=True))
    classifier.eval()

    restorer = load_ai_restoration_model("model_weights/ai_restoration_net.pt", device="cpu")
    restorer.eval()

    samples = []
    with open("dataset/gtsrb_official/GT-final_test.csv", "r") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            fpath = os.path.join("dataset/gtsrb_official/GTSRB/Final_Test/Images", row["Filename"])
            if os.path.exists(fpath):
                samples.append((fpath, int(row["ClassId"])))

    random.seed(42)
    selected = random.sample(samples, 30)

    print("\n=== EVALUATING SPECIFIC DEGRADATION TYPES ===")
    
    # 1. Defocus Blur Test
    print("\n--- 1. Defocus Blur ---")
    blur_correct_before = 0
    blur_correct_after = 0
    blur_psnr_before = []
    blur_psnr_after = []
    
    for fpath, cid in selected:
        clean_bgr = cv2.imread(fpath)
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        
        # Defocus blur
        blurred_rgb = cv2.GaussianBlur(clean_rgb, (7, 7), 2.2)
        blurred_bgr = cv2.cvtColor(blurred_rgb, cv2.COLOR_BGR2RGB)
        
        # Enhanced pipeline
        res_bgr, _ = enhance_traffic_sign_image(blurred_bgr, use_ai_model=True, device="cpu")
        res_rgb = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
        
        psnr_b = cv2.PSNR(blurred_rgb, clean_rgb)
        psnr_r = cv2.PSNR(res_rgb, clean_rgb)
        blur_psnr_before.append(psnr_b)
        blur_psnr_after.append(psnr_r)
        
        p_b = run_model_inference(classifier, Image.fromarray(blurred_rgb))
        p_r = run_model_inference(classifier, Image.fromarray(res_rgb))
        
        if p_b["predicted_class_id"] == cid:
            blur_correct_before += 1
        if p_r["predicted_class_id"] == cid:
            blur_correct_after += 1

    print(f"Blur Accuracy: {blur_correct_before}/30 ({blur_correct_before/30*100:.1f}%) -> {blur_correct_after}/30 ({blur_correct_after/30*100:.1f}%)")
    print(f"Blur PSNR: {np.mean(blur_psnr_before):.2f} dB -> {np.mean(blur_psnr_after):.2f} dB")

    # 2. Sensor Noise Test
    print("\n--- 2. Sensor Noise ---")
    noise_correct_before = 0
    noise_correct_after = 0
    noise_psnr_before = []
    noise_psnr_after = []
    
    for fpath, cid in selected:
        clean_bgr = cv2.imread(fpath)
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        
        noise = np.random.normal(0, 18, clean_rgb.shape).astype(np.float32)
        noisy_rgb = np.clip(clean_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        noisy_bgr = cv2.cvtColor(noisy_rgb, cv2.COLOR_RGB2BGR)
        
        res_bgr, _ = enhance_traffic_sign_image(noisy_bgr, use_ai_model=True, device="cpu")
        res_rgb = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
        
        psnr_b = cv2.PSNR(noisy_rgb, clean_rgb)
        psnr_r = cv2.PSNR(res_rgb, clean_rgb)
        noise_psnr_before.append(psnr_b)
        noise_psnr_after.append(psnr_r)
        
        p_b = run_model_inference(classifier, Image.fromarray(noisy_rgb))
        p_r = run_model_inference(classifier, Image.fromarray(res_rgb))
        
        if p_b["predicted_class_id"] == cid:
            noise_correct_before += 1
        if p_r["predicted_class_id"] == cid:
            noise_correct_after += 1

    print(f"Noise Accuracy: {noise_correct_before}/30 ({noise_correct_before/30*100:.1f}%) -> {noise_correct_after}/30 ({noise_correct_after/30*100:.1f}%)")
    print(f"Noise PSNR: {np.mean(noise_psnr_before):.2f} dB -> {np.mean(noise_psnr_after):.2f} dB")

    # 3. Low-Light / Underexposure Test
    print("\n--- 3. Low-Light Underexposure ---")
    dark_correct_before = 0
    dark_correct_after = 0
    dark_psnr_before = []
    dark_psnr_after = []
    
    for fpath, cid in selected:
        clean_bgr = cv2.imread(fpath)
        clean_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
        
        # Low light
        dark_rgb = np.clip((clean_rgb.astype(np.float32) / 255.0) ** 2.2 * 0.5 * 255.0, 0, 255).astype(np.uint8)
        dark_bgr = cv2.cvtColor(dark_rgb, cv2.COLOR_RGB2BGR)
        
        res_bgr, _ = enhance_traffic_sign_image(dark_bgr, use_ai_model=True, device="cpu")
        res_rgb = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
        
        psnr_b = cv2.PSNR(dark_rgb, clean_rgb)
        psnr_r = cv2.PSNR(res_rgb, clean_rgb)
        dark_psnr_before.append(psnr_b)
        dark_psnr_after.append(psnr_r)
        
        p_b = run_model_inference(classifier, Image.fromarray(dark_rgb))
        p_r = run_model_inference(classifier, Image.fromarray(res_rgb))
        
        if p_b["predicted_class_id"] == cid:
            dark_correct_before += 1
        if p_r["predicted_class_id"] == cid:
            dark_correct_after += 1

    print(f"Low-Light Accuracy: {dark_correct_before}/30 ({dark_correct_before/30*100:.1f}%) -> {dark_correct_after}/30 ({dark_correct_after/30*100:.1f}%)")
    print(f"Low-Light PSNR: {np.mean(dark_psnr_before):.2f} dB -> {np.mean(dark_psnr_after):.2f} dB")

if __name__ == "__main__":
    test_pipeline()
