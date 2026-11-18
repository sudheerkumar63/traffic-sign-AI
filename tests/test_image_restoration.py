"""
Automated Integration and Unit Tests for AI Traffic Sign Image Restoration & Dual Recognition Pipeline.
Tests:
- Quantitative image quality assessment (blur, noise, brightness, contrast, fog)
- Explicit detection of 'Image quality insufficient for reliable recognition.' on severe blur
- Pretrained AI neural network restoration execution (TrafficSignRestorationCNN)
- Non-destructive image preservation
- Dual model classification (original vs restored) with confidence deltas and inference times
- Honest reporting when classification model is unloaded (never fake predictions)
"""

import os
import pytest
import numpy as np
import cv2
from PIL import Image

from ml.enhancement import (
    estimate_blur, estimate_noise, estimate_brightness_contrast,
    estimate_fog_haze, assess_image_quality, enhance_traffic_sign_image,
    compare_predictions, cv2_to_base64
)
from ml.restoration_model import TrafficSignRestorationCNN, restore_image_ai, load_ai_restoration_model
from ml.dataset import draw_traffic_sign
from backend.main import state, enhance_image_endpoint

@pytest.fixture
def clean_traffic_sign_bgr():
    """Generates a clean synthetic GTSRB Stop sign (Class 14)."""
    pil_img = draw_traffic_sign(14, size=128)
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

@pytest.fixture
def degraded_traffic_sign_bgr(clean_traffic_sign_bgr):
    """Applies darkness, blur, and sensor noise to create a degraded sign."""
    # 1. Underexposure
    degraded = (clean_traffic_sign_bgr.astype(np.float32) * 0.45).astype(np.uint8)
    # 2. Optical blur
    degraded = cv2.GaussianBlur(degraded, (5, 5), 1.8).astype(np.float32)
    # 3. Sensor noise added
    noise = np.random.normal(0, 16.0, degraded.shape)
    degraded = np.clip(degraded + noise, 0, 255).astype(np.uint8)
    return degraded

@pytest.fixture
def severely_blurred_sign_bgr(clean_traffic_sign_bgr):
    """Applies extreme blur rendering the sign unreadable."""
    return cv2.GaussianBlur(clean_traffic_sign_bgr, (27, 27), 9.0)


def test_image_quality_assessment_metrics(clean_traffic_sign_bgr, degraded_traffic_sign_bgr):
    """Verify quantitative metric calculations for clean vs degraded sign."""
    clean_report = assess_image_quality(clean_traffic_sign_bgr)
    degraded_report = assess_image_quality(degraded_traffic_sign_bgr)
    
    assert "readability_score" in clean_report
    assert "metrics" in clean_report
    assert clean_report["readability_score"] > degraded_report["readability_score"]
    
    # Degraded image should have lower blur variance and higher noise
    assert degraded_report["metrics"]["blur_laplacian_variance"] < clean_report["metrics"]["blur_laplacian_variance"]
    assert degraded_report["metrics"]["noise_sigma"] > clean_report["metrics"]["noise_sigma"]


def test_insufficient_quality_detection(severely_blurred_sign_bgr):
    """Verify exact requirement: display 'Image quality insufficient for reliable recognition.' on severe blur."""
    report = assess_image_quality(severely_blurred_sign_bgr)
    
    assert report["insufficient_for_recognition"] is True
    assert "Image quality insufficient for reliable recognition." in report["warnings"]
    assert report["reliability_warning"] == "Image quality insufficient for reliable recognition."


def test_ai_neural_restoration_execution(degraded_traffic_sign_bgr):
    """Verify AI restoration neural network runs and processes real pixels."""
    model = load_ai_restoration_model("model_weights/ai_restoration_net.pt", device="cpu")
    assert isinstance(model, TrafficSignRestorationCNN)
    
    restored = restore_image_ai(model, degraded_traffic_sign_bgr, device="cpu")
    assert restored.shape == degraded_traffic_sign_bgr.shape
    assert restored.dtype == np.uint8
    
    # Restored image must not be an identical dummy copy of the degraded input
    pixel_diff = np.mean(np.abs(restored.astype(float) - degraded_traffic_sign_bgr.astype(float)))
    assert pixel_diff > 1.0, "AI restoration did not visibly process image pixels"


def test_enhancement_preserves_original_image(degraded_traffic_sign_bgr):
    """Verify that original image input buffer is never modified."""
    original_copy = degraded_traffic_sign_bgr.copy()
    enhanced, steps = enhance_traffic_sign_image(degraded_traffic_sign_bgr, use_ai_model=True)
    
    # Check original input unchanged
    np.testing.assert_array_equal(degraded_traffic_sign_bgr, original_copy)
    # At minimum 1 adaptive step + AI neural restoration must be applied
    assert len(steps) >= 1
    assert any("Restoration" in s or "Neural" in s or "RCAB" in s for s in steps)


def test_prediction_comparison_logic():
    """Verify comparison accurately computes delta confidence and improvement status."""
    orig = {
        "class_id": 14,
        "class_name": "Stop",
        "confidence": 0.65,
        "entropy": 1.45,
        "margin": 0.30
    }
    # Improved scenario
    enh_improved = {
        "class_id": 14,
        "class_name": "Stop",
        "confidence": 0.88,
        "entropy": 0.72,
        "margin": 0.65
    }
    comp_imp = compare_predictions(orig, enh_improved)
    assert comp_imp["status"] == "improved"
    assert comp_imp["confidence_delta_percentage"] == 23.0
    assert comp_imp["same_class_predicted"] is True
    assert comp_imp["improved"] is True
    assert "improved" in comp_imp["summary"].lower()
    
    # Reduced scenario
    enh_reduced = {
        "class_id": 14,
        "class_name": "Stop",
        "confidence": 0.52,
        "entropy": 1.80,
        "margin": 0.15
    }
    comp_red = compare_predictions(orig, enh_reduced)
    assert comp_red["status"] == "reduced"
    assert comp_red["confidence_delta_percentage"] == -13.0


def test_enhance_endpoint_dual_recognition(clean_traffic_sign_bgr):
    """Verify /api/enhance executes 4-view analysis, dual GTSRB predictions, and top-5 rankings."""
    b64 = cv2_to_base64(clean_traffic_sign_bgr)
    res = enhance_image_endpoint(image_base64=b64)
    
    assert res["status"] == "ENHANCED"
    assert "original_image_base64" in res
    assert "enhanced_image_base64" in res
    assert "original_quality" in res
    assert "enhanced_quality" in res
    assert res["model_loaded"] is True
    
    # Dual predictions check
    assert res["original_prediction"] is not None
    assert res["enhanced_prediction"] is not None
    assert "top5" in res["original_prediction"]
    assert len(res["original_prediction"]["top5"]) == 5
    assert "inference_time_ms" in res["original_prediction"]
    assert "inference_time_ms" in res["enhanced_prediction"]
    
    # Comparison check
    assert res["prediction_comparison"] is not None
    assert "confidence_delta_percentage" in res["prediction_comparison"]


def test_honest_reporting_when_model_unloaded(clean_traffic_sign_bgr):
    """Verify that when model is unloaded, honest status is reported without fake predictions."""
    saved_model = state.model
    state.model = None
    try:
        b64 = cv2_to_base64(clean_traffic_sign_bgr)
        res = enhance_image_endpoint(image_base64=b64)
        
        assert res["model_loaded"] is False
        assert "not loaded" in res["model_status"]
        assert res["original_prediction"] is None
        assert res["enhanced_prediction"] is None
    finally:
        state.model = saved_model
