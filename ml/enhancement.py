"""
Comprehensive Traffic Sign Image Quality Assessment, AI-Powered Restoration, and Analysis Pipeline
Implements:
- Quantitative Quality Metrics:
  * Blur detection via Laplacian variance
  * Noise estimation via high-frequency residual standard deviation (Donoho / Immerkaer MAD)
  * Brightness and contrast analysis in perceptual color spaces
  * Fog / haze visibility estimation via dark channel prior approximation
  * Composite Readability Index (0 - 100)
- AI-Powered Multi-Stage Adaptive Restoration:
  * Pretrained Deep Residual Channel-Attention Restoration CNN (TrafficSignRestorationCNN)
  * Atmospheric scattering inversion (Koschmieder dark-channel defogging)
  * Low-light adaptive gamma correction & CLAHE in LAB luminance space
  * Calibrated edge deblurring and border sharpening
  * Adaptive routing: preserves already sharp, high-quality signs without overprocessing
- Recognition Reliability Diagnostics & Non-Fabricated Evaluation:
  * Honest evaluation: flags when enhancement reduces confidence or shifts class
  * Before-and-after quality comparison table with delta metrics
  * Critical warning: "Image quality insufficient for reliable recognition."
"""

import os
import cv2
import numpy as np
from PIL import Image
import io
import base64
from typing import Dict, Any, Tuple, Optional, List

# Lazy reference to AI Neural Restorer
_ai_restorer = None

def get_ai_restorer(device: str = "cpu"):
    """Returns singleton instance of trained TrafficSignRestorationCNN."""
    global _ai_restorer
    if _ai_restorer is None:
        try:
            from ml.restoration_model import load_ai_restoration_model
            weights_path = "model_weights/ai_restoration_net.pt"
            _ai_restorer = load_ai_restoration_model(weights_path, device=device)
        except Exception as e:
            print(f"[AI Restorer] Initialization warning: {e}")
            _ai_restorer = None
    return _ai_restorer


def reload_ai_restorer(device: str = "cpu"):
    """Forces reloading of the AI restoration model checkpoint."""
    global _ai_restorer
    try:
        from ml.restoration_model import load_ai_restoration_model
        weights_path = "model_weights/ai_restoration_net.pt"
        _ai_restorer = load_ai_restoration_model(weights_path, device=device)
    except Exception as e:
        print(f"[AI Restorer] Reload warning: {e}")
        _ai_restorer = None
    return _ai_restorer


def estimate_blur(gray_img: np.ndarray) -> Tuple[float, str]:
    """
    Computes variance of the Laplacian.
    Lower values indicate heavy blur; higher indicates sharp edges.
    """
    laplacian = cv2.Laplacian(gray_img, cv2.CV_64F)
    variance = float(laplacian.var())
    
    if variance < 35.0:
        status = "Severe / Extreme Blur"
    elif variance < 65.0:
        status = "Heavy Blur"
    elif variance < 125.0:
        status = "Moderate Blur"
    elif variance < 250.0:
        status = "Slight Blur"
    else:
        status = "Sharp"
        
    return round(variance, 2), status


def estimate_noise(gray_img: np.ndarray) -> Tuple[float, str]:
    """
    Estimates standard deviation of Gaussian/sensor noise using 
    the Immerkaer / Donoho median absolute deviation method.
    """
    H, W = gray_img.shape
    if H < 5 or W < 5:
        return 0.0, "Low Noise"
    M = np.array([[1, -2, 1],
                  [-2, 4, -2],
                  [1, -2, 1]], dtype=np.float32)
    filtered = cv2.filter2D(gray_img.astype(np.float32), -1, M)
    sigma = np.sum(np.abs(filtered)) * np.sqrt(0.5 * np.pi) / (6.0 * (W - 2) * (H - 2))
    sigma = float(sigma)
    
    if sigma > 14.0:
        status = "High Noise"
    elif sigma > 7.0:
        status = "Moderate Noise"
    else:
        status = "Low Noise"
        
    return round(sigma, 2), status


def estimate_brightness_contrast(bgr_img: np.ndarray) -> Tuple[float, str, float, str]:
    """
    Computes average luminance and standard deviation of luminance (contrast).
    """
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    
    if brightness < 60:
        b_status = "Very Dark / Low Light"
    elif brightness < 100:
        b_status = "Dim"
    elif brightness > 210:
        b_status = "Overexposed / Glare"
    else:
        b_status = "Optimal Brightness"
        
    if contrast < 25:
        c_status = "Very Low Contrast"
    elif contrast < 45:
        c_status = "Sub-optimal Contrast"
    else:
        c_status = "Good Contrast"
        
    return round(brightness, 1), b_status, round(contrast, 1), c_status


def estimate_fog_haze(bgr_img: np.ndarray) -> Tuple[float, str]:
    """
    Estimates haze density using Dark Channel Prior minimum intensity.
    Atmospheric scattering increases minimum intensity across RGB channels.
    """
    min_channel = np.min(bgr_img, axis=2)
    k_size = min(15, max(3, min(bgr_img.shape[:2]) // 4))
    if k_size % 2 == 0:
        k_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    dark_channel = cv2.erode(min_channel, kernel)
    haze_score = float(np.mean(dark_channel))
    
    if haze_score > 105:
        status = "Dense Fog / Haze"
    elif haze_score > 60:
        status = "Moderate Fog"
    elif haze_score > 35:
        status = "Light Haze"
    else:
        status = "Clear Atmosphere"
        
    return round(haze_score, 1), status


def calculate_readability_score(
    blur_score: float,
    noise_score: float,
    brightness: float,
    contrast: float,
    fog_score: float
) -> Tuple[float, str, List[str], bool]:
    """
    Calculates a combined readability score (0 to 100), warning flags,
    and checks whether image quality is insufficient for reliable recognition.
    """
    warnings = []
    insufficient = False
    
    # Critical blur check: below 35.0 means sign features cannot be isolated
    if blur_score < 35.0:
        warnings.append("Image quality insufficient for reliable recognition.")
        insufficient = True
    elif blur_score < 75.0:
        warnings.append("Significant optical or motion blur detected.")
        
    # Contrast penalty: ideal >= 50
    contrast_factor = min(1.0, contrast / 50.0)
    if contrast < 22.0:
        warnings.append("Very low contrast impairs traffic sign boundary and symbol detection.")
    elif contrast < 35.0:
        warnings.append("Sub-optimal contrast detected.")
        
    # Brightness penalty: ideal around 130
    dist_from_ideal_b = abs(brightness - 130.0) / 130.0
    brightness_factor = max(0.1, 1.0 - dist_from_ideal_b)
    if brightness < 55:
        warnings.append("Severe low-light conditions (underexposure / nighttime).")
    elif brightness > 215:
        warnings.append("Severe headlight glare or overexposure detected.")
        
    # Noise penalty: ideal <= 6.0
    noise_factor = max(0.2, 1.0 - (noise_score / 35.0))
    if noise_score > 12.0:
        warnings.append("High digital sensor noise or rain streak artifacts.")
        
    # Fog penalty: ideal <= 30
    fog_factor = max(0.2, 1.0 - (fog_score / 150.0))
    if fog_score > 70:
        warnings.append("Dense atmospheric fog degrades optical transmission.")
        
    # Weighted composite score
    blur_factor = min(1.0, blur_score / 200.0)
    readability = (
        blur_factor * 30.0 +
        contrast_factor * 25.0 +
        brightness_factor * 20.0 +
        noise_factor * 15.0 +
        fog_factor * 10.0
    )
    readability = round(float(np.clip(readability, 0.0, 100.0)), 1)
    
    if readability < 25.0:
        insufficient = True
        if "Image quality insufficient for reliable recognition." not in warnings:
            warnings.append("Image quality insufficient for reliable recognition.")
            
    if readability >= 75:
        grade = "High Readability"
    elif readability >= 50:
        grade = "Moderate Readability"
    elif readability >= 30:
        grade = "Marginal / Degraded"
    else:
        grade = "Severely Impaired"
        
    return readability, grade, warnings, insufficient


def assess_image_quality(bgr_img: np.ndarray) -> Dict[str, Any]:
    """Runs complete quantitative image quality inspection."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    blur_score, blur_status = estimate_blur(gray)
    noise_score, noise_status = estimate_noise(gray)
    brightness, b_status, contrast, c_status = estimate_brightness_contrast(bgr_img)
    fog_score, fog_status = estimate_fog_haze(bgr_img)
    
    readability, grade, warnings, insufficient = calculate_readability_score(
        blur_score, noise_score, brightness, contrast, fog_score
    )
    
    # Specific standard reliability warning
    reliability_warning = (
        "Image quality insufficient for reliable recognition."
        if insufficient else (
            "Notice: AI restoration improves visual clarity, but cannot recover completely missing details. Recognition of degraded signs must be verified."
            if readability < 60.0 else None
        )
    )
    
    return {
        "readability_score": readability,
        "readability_grade": grade,
        "warnings": warnings,
        "insufficient_for_recognition": insufficient,
        "reliability_warning": reliability_warning,
        "metrics": {
            "blur_laplacian_variance": blur_score,
            "blur_status": blur_status,
            "noise_sigma": noise_score,
            "noise_status": noise_status,
            "brightness_mean": brightness,
            "brightness_status": b_status,
            "contrast_std": contrast,
            "contrast_status": c_status,
            "fog_dark_channel": fog_score,
            "fog_status": fog_status
        }
    }


def compare_image_qualities(orig_q: Dict[str, Any], enh_q: Dict[str, Any]) -> Dict[str, Any]:
    """Calculates before vs after deltas for all key quality dimensions."""
    m_orig = orig_q.get("metrics", {})
    m_enh = enh_q.get("metrics", {})
    
    return {
        "readability_delta": round(enh_q.get("readability_score", 0.0) - orig_q.get("readability_score", 0.0), 1),
        "blur_variance_delta": round(
            m_enh.get("blur_laplacian_variance", 0.0) - m_orig.get("blur_laplacian_variance", 0.0), 2
        ),
        "noise_sigma_delta": round(
            m_enh.get("noise_sigma", 0.0) - m_orig.get("noise_sigma", 0.0), 2
        ),
        "brightness_delta": round(
            m_enh.get("brightness_mean", 0.0) - m_orig.get("brightness_mean", 0.0), 1
        ),
        "contrast_delta": round(
            m_enh.get("contrast_std", 0.0) - m_orig.get("contrast_std", 0.0), 1
        ),
        "fog_dark_channel_delta": round(
            m_enh.get("fog_dark_channel", 0.0) - m_orig.get("fog_dark_channel", 0.0), 1
        )
    }


def defog_atmospheric_scattering(bgr_img: np.ndarray, fog_score: float) -> Tuple[np.ndarray, bool]:
    """
    Applies atmospheric scattering inversion based on Koschmieder's Law and Dark Channel Prior.
    Recovers scene radiance J(x) = (I(x) - A) / max(t(x), t0) + A.
    """
    if fog_score < 40.0:
        return bgr_img, False
        
    norm_img = bgr_img.astype(np.float32) / 255.0
    dark = np.min(norm_img, axis=2)
    k = min(15, max(3, min(bgr_img.shape[:2]) // 4))
    if k % 2 == 0:
        k += 1
    dark = cv2.erode(dark, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    
    # Atmospheric light estimate A (top 0.1% brightest pixels in dark channel)
    num_pixels = dark.size
    num_top = max(1, int(num_pixels * 0.001))
    indices = np.argpartition(dark.ravel(), -num_top)[-num_top:]
    A = np.mean(norm_img.reshape(-1, 3)[indices], axis=0)
    A = np.clip(A, 0.35, 0.95)
    
    # Transmission map t(x)
    omega = 0.85
    transmission = 1.0 - omega * (dark / (np.max(A) + 1e-6))
    transmission = np.clip(transmission, 0.25, 1.0)
    transmission = cv2.GaussianBlur(transmission, (k, k), 0)
    
    # Recover radiance
    recovered = np.empty_like(norm_img)
    for c in range(3):
        recovered[:, :, c] = (norm_img[:, :, c] - A[c]) / transmission + A[c]
        
    recovered = np.clip(recovered * 255.0, 0, 255).astype(np.uint8)
    return recovered, True


def enhance_traffic_sign_image(
    bgr_img: np.ndarray,
    use_ai_model: bool = True,
    device: str = "cpu"
) -> Tuple[np.ndarray, List[str]]:
    """
    Adaptive multi-stage AI and optical restoration pipeline:
    1. Atmospheric Scattering Defogging (Koschmieder Dark Channel Prior inversion)
    2. Adaptive Illumination & CLAHE in LAB luminance space
    3. Pretrained AI Neural Restoration (TrafficSignRestorationCNN with RCAB)
    4. Calibrated Edge Deblurring for boundary & symbol recovery
    
    Guarantees:
    - Preserves original input image buffer without modification.
    - Preserves traffic sign colors, shapes, borders, text, and arrows.
    - Returns (enhanced_bgr, applied_steps).
    """
    applied_steps = []
    # Strict buffer preservation: work on a fresh clone
    enhanced = bgr_img.copy()
    
    # Initial assessment for adaptive routing
    quality = assess_image_quality(enhanced)
    metrics = quality["metrics"]
    blur_val = metrics["blur_laplacian_variance"]
    noise_val = metrics["noise_sigma"]
    bright_val = metrics["brightness_mean"]
    contrast_val = metrics["contrast_std"]
    fog_val = metrics["fog_dark_channel"]
    
    # 1. Atmospheric Defogging (only when dark channel indicates dense atmospheric haze)
    if fog_val > 55.0:
        enhanced, applied = defog_atmospheric_scattering(enhanced, fog_val)
        if applied:
            applied_steps.append("Atmospheric Scattering Inversion (Dark-Channel Defogging)")
            
    # 2. Adaptive Low-Light Illumination & Local Contrast in LAB space
    # Only adjust when illumination is severely deficient
    if bright_val < 75.0 or contrast_val < 24.0:
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        mean_l = float(np.mean(l))
        
        if mean_l < 75.0:
            gamma = 1.35 if mean_l < 50.0 else 1.18
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)]).astype("uint8")
            l = cv2.LUT(l, table)
            applied_steps.append(f"Adaptive Low-Light Illumination Recovery (γ={gamma})")
            
        if contrast_val < 24.0:
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(6, 6))
            l = clahe.apply(l)
            applied_steps.append("Gentle Local Contrast Regularization")
            
        lab = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
    # 3. Edge-Preserving Denoising (Applied specifically when sensor noise is detected)
    if noise_val > 6.5:
        enhanced = cv2.bilateralFilter(enhanced, d=5, sigmaColor=28, sigmaSpace=28)
        applied_steps.append("Edge-Preserving Bilateral Denoising")
        
    # 4. Deep Neural Restoration (TrafficSignRestorationCNN with RCAB)
    if use_ai_model:
        restorer = get_ai_restorer(device=device)
        if restorer is not None:
            try:
                from ml.restoration_model import restore_image_ai
                enhanced = restore_image_ai(restorer, enhanced, device=device)
                applied_steps.append("Deep Residual Channel-Attention Restoration (RCAB Deblurring & Denoising)")
            except Exception as e:
                applied_steps.append(f"AI Restorer Fallback ({str(e)})")
                
    # 5. Border & Symbol Sharpening (ONLY when blur is significant AND image is not noisy)
    if blur_val < 90.0 and noise_val < 6.5:
        gaussian = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
        enhanced = cv2.addWeighted(enhanced, 1.20, gaussian, -0.20, 0)
        applied_steps.append("Calibrated Geometric Border Sharpening")
        
    if not applied_steps:
        applied_steps.append("Preserved High-Quality Clean Original Signal")
        
    return enhanced, applied_steps


def compare_predictions(orig_pred: Dict[str, Any], enh_pred: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes comparative recognition metrics between original and restored images:
    - Confidence delta (percentage points)
    - Entropy delta (uncertainty shift in bits)
    - Margin delta (separation shift)
    - Top-1 agreement flag
    - Honest evaluation flag: highlights when enhancement did NOT improve recognition
    """
    c_orig = float(orig_pred["confidence"])
    c_enh = float(enh_pred["confidence"])
    conf_delta = round((c_enh - c_orig) * 100.0, 2)
    
    h_orig = float(orig_pred.get("entropy", 0.0))
    h_enh = float(enh_pred.get("entropy", 0.0))
    entropy_delta = round(h_enh - h_orig, 4)
    
    m_orig = float(orig_pred.get("margin", 0.0))
    m_enh = float(enh_pred.get("margin", 0.0))
    margin_delta = round(m_enh - m_orig, 4)
    
    same_class = orig_pred["class_id"] == enh_pred["class_id"]
    
    improved = False
    flag_notice = None
    
    if conf_delta > 0.5 and same_class:
        status = "improved"
        improved = True
        summary = f"Restoration improved recognition confidence by +{conf_delta:.1f}% ({c_orig*100:.1f}% → {c_enh*100:.1f}%). Both branches agree on class #{orig_pred['class_id']} ({orig_pred['class_name']})."
    elif conf_delta < -0.5:
        status = "reduced"
        improved = False
        if same_class:
            flag_notice = f"Notice: AI restoration reduced recognition confidence by {abs(conf_delta):.1f}%. Raw original features provided clearer signal."
            summary = f"Restoration reduced model confidence by {abs(conf_delta):.1f}% ({c_orig*100:.1f}% → {c_enh*100:.1f}%). Sign confirmed as {orig_pred['class_name']}."
        else:
            flag_notice = f"Warning: AI restoration caused classification shift from #{orig_pred['class_id']} ({orig_pred['class_name']}) to #{enh_pred['class_id']} ({enh_pred['class_name']}). Original prediction should be prioritized."
            summary = f"Restoration altered classification: original predicted #{orig_pred['class_id']} ({orig_pred['class_name']}, {c_orig*100:.1f}%), restored predicted #{enh_pred['class_id']} ({enh_pred['class_name']}, {c_enh*100:.1f}%)."
    elif not same_class:
        status = "reduced"
        improved = False
        flag_notice = f"Warning: AI restoration altered predicted sign from #{orig_pred['class_id']} ({orig_pred['class_name']}) to #{enh_pred['class_id']} ({enh_pred['class_name']}). Raw original image signal should take precedence."
        summary = f"Predictions disagree: original predicts #{orig_pred['class_id']} ({orig_pred['class_name']}), restored predicts #{enh_pred['class_id']} ({enh_pred['class_name']})."
    else:
        status = "unchanged"
        improved = False
        summary = f"Model confidence remained stable ({c_orig*100:.1f}% vs {c_enh*100:.1f}%). Both branches agree on {orig_pred['class_name']}."
        
    return {
        "status": status,
        "improved": improved,
        "confidence_delta_percentage": conf_delta,
        "entropy_delta_bits": entropy_delta,
        "margin_delta": margin_delta,
        "same_class_predicted": same_class,
        "flag_notice": flag_notice,
        "summary": summary
    }


def pil_to_base64(img: Image.Image) -> str:
    buffered = io.BytesIO()
    img.save(buffered, format="JPEG", quality=92)
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


def cv2_to_base64(bgr_img: np.ndarray) -> str:
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    return pil_to_base64(pil_img)


def base64_to_cv2(b64_str: str) -> np.ndarray:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    img_data = base64.b64decode(b64_str)
    pil_img = Image.open(io.BytesIO(img_data)).convert("RGB")
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
