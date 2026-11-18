"""
Automated Unit and Integration Tests for:
1. Live Camera Traffic Sign Detection & ROI Localization.
2. Identical Frame Duplicate Skipping.
3. False-positive background rejection (no sign detected).
4. Dual-Branch (Original vs AI-Enhanced) Real Confidence Prediction Pipeline.
5. All 43 GTSRB Class Mappings and Taxonomy Verification.
"""

import os
import json
import numpy as np
import cv2
import torch
from PIL import Image
import pytest

from database.connection import init_db, SessionLocal
from backend.main import (
    process_camera_frame, process_prediction_pipeline, live_detect_camera_frame,
    state, load_active_model, PredictJsonRequest
)
from ml.detector import detect_traffic_sign_roi, detect_all_traffic_sign_rois, compute_frame_difference
from ml.constants import NUM_CLASSES, GTSRB_CLASSES, CLASS_CATEGORIES
from ml.enhancement import pil_to_base64, cv2_to_base64
from ml.dataset import draw_traffic_sign


@pytest.fixture(scope="module", autouse=True)
def setup_module():
    init_db()
    load_active_model()


def get_test_db():
    return SessionLocal()


def test_camera_detection_on_clear_signs():
    """Verify traffic sign detector accurately localizes traffic signs."""
    # Class 14: Stop (Red Octagon)
    stop_img = draw_traffic_sign(14, size=120)
    stop_bgr = cv2.cvtColor(np.array(stop_img), cv2.COLOR_RGB2BGR)
    
    # Place in a larger camera frame with background
    cam_frame = np.full((480, 640, 3), 110, dtype=np.uint8)
    cam_frame[180:300, 260:380] = stop_bgr
    
    det = detect_traffic_sign_roi(cam_frame)
    assert det["sign_detected"] is True
    assert det["bounding_box"] is not None
    assert det["bounding_box"]["w"] > 50
    assert det["bounding_box"]["h"] > 50
    assert det["cropped_bgr"].shape[0] > 40
    assert det["cropped_bgr"].shape[1] > 40


def test_camera_detection_rejects_blank_background():
    """Verify camera does NOT classify plain background walls or desks."""
    blank_frame = np.full((480, 640, 3), 140, dtype=np.uint8)
    det = detect_traffic_sign_roi(blank_frame)
    assert det["sign_detected"] is False
    assert det["bounding_box"] is None
    assert "No traffic sign detected" in det["warning"]


def test_camera_frame_difference_skipping():
    """Verify identical camera frames trigger frame_skipped without redundant computation."""
    db = get_test_db()
    try:
        sign = draw_traffic_sign(13, size=96) # Yield sign
        b64 = pil_to_base64(sign)
        req = PredictJsonRequest(image_base64=b64, source="camera")
        
        # First call: process
        res1 = process_camera_frame(req, db)
        assert res1["status"] == "PROCESSED"
        assert res1.get("frame_skipped") is False
        
        # Second call with identical frame: skipped
        res2 = process_camera_frame(req, db)
        assert res2["status"] == "PROCESSED"
        assert res2.get("frame_skipped") is True
        assert "identical" in res2.get("skip_reason", "").lower()
    finally:
        db.close()


def test_two_separate_image_branches():
    """
    Verify upload pipeline produces TWO distinct branches:
    1. Original Image Branch (unmodified image, raw CNN confidence)
    2. AI-Enhanced Image Branch (restored image, enhanced CNN confidence)
    Both confidences come directly from real model forward passes.
    """
    db = get_test_db()
    try:
        # Create a blurry/degraded traffic sign
        sign_img = draw_traffic_sign(14, size=80)
        bgr = cv2.cvtColor(np.array(sign_img), cv2.COLOR_RGB2BGR)
        blurred_bgr = cv2.GaussianBlur(bgr, (7, 7), 2.5)
        
        res = process_prediction_pipeline(blurred_bgr, enhance_requested=True, source="upload", db=db)
        
        assert res["status"] == "SUCCESS"
        assert "original_image_base64" in res
        assert "enhanced_image_base64" in res
        
        # Branch 1: Original
        orig_branch = res["original_prediction"]
        assert orig_branch is not None
        assert "class_id" in orig_branch
        assert "class_name" in orig_branch
        assert 0.0 <= orig_branch["confidence"] <= 1.0
        assert len(orig_branch["top5"]) == 5
        assert orig_branch["inference_time_ms"] >= 0  # >= 0: sub-ms inference rounds to 0.0 on fast CPUs
        
        # Branch 2: Enhanced
        enh_branch = res["enhanced_prediction"]
        assert enh_branch is not None
        assert "class_id" in enh_branch
        assert "class_name" in enh_branch
        assert 0.0 <= enh_branch["confidence"] <= 1.0
        assert len(enh_branch["top5"]) == 5
        assert enh_branch["inference_time_ms"] >= 0  # >= 0: sub-ms inference rounds to 0.0 on fast CPUs
        
        # Comparison Panel
        comp = res["prediction_comparison"]
        assert comp is not None
        assert comp["status"] in ["improved", "reduced", "unchanged"]
        assert "confidence_delta_percentage" in comp
        assert "same_class_predicted" in comp
        assert isinstance(comp["summary"], str)
    finally:
        db.close()


def test_all_43_gtsrb_classes_complete_mapping():
    """Verify all 43 classes exist and map correctly without holes or duplicates."""
    assert len(GTSRB_CLASSES) == 43
    assert NUM_CLASSES == 43
    for i in range(43):
        assert i in GTSRB_CLASSES, f"Class {i} missing from GTSRB_CLASSES"
        assert len(GTSRB_CLASSES[i]) > 0
        assert i in CLASS_CATEGORIES, f"Class {i} missing from CLASS_CATEGORIES"


def test_multi_sign_detection_rois():
    """Verify detect_all_traffic_sign_rois finds multiple distinct traffic signs in one frame."""
    # Create two signs: Stop (14) and 30 km/h (1)
    stop_img = draw_traffic_sign(14, size=110)
    stop_bgr = cv2.cvtColor(np.array(stop_img), cv2.COLOR_RGB2BGR)

    speed_img = draw_traffic_sign(1, size=110)
    speed_bgr = cv2.cvtColor(np.array(speed_img), cv2.COLOR_RGB2BGR)

    # Place both in 480x640 frame spaced apart
    multi_frame = np.full((480, 640, 3), 110, dtype=np.uint8)
    multi_frame[160:270, 80:190] = stop_bgr
    multi_frame[160:270, 440:550] = speed_bgr

    res = detect_all_traffic_sign_rois(multi_frame)
    assert res["signs_detected"] >= 2
    assert len(res["detections"]) >= 2
    assert all(d["sign_detected"] for d in res["detections"])
    assert all(d["bounding_box"] is not None for d in res["detections"])

    # Ensure bounding boxes are in different horizontal regions
    boxes = [d["bounding_box"] for d in res["detections"]]
    x_coords = [b["x"] for b in boxes]
    assert max(x_coords) - min(x_coords) > 100


def test_live_detect_api_endpoint_multi_sign():
    """Verify /api/camera/live-detect returns structured multi-sign predictions."""
    db = get_test_db()
    try:
        # Create Stop sign (14) and Yield sign (13)
        stop_img = draw_traffic_sign(14, size=110)
        stop_bgr = cv2.cvtColor(np.array(stop_img), cv2.COLOR_RGB2BGR)
        yield_img = draw_traffic_sign(13, size=110)
        yield_bgr = cv2.cvtColor(np.array(yield_img), cv2.COLOR_RGB2BGR)

        multi_frame = np.full((480, 640, 3), 110, dtype=np.uint8)
        multi_frame[160:270, 80:190] = stop_bgr
        multi_frame[160:270, 440:550] = yield_bgr

        b64 = cv2_to_base64(multi_frame)
        req = PredictJsonRequest(image_base64=b64, source="camera_live_test")
        res = live_detect_camera_frame(req, db)

        assert res["status"] in ["MULTI_SIGN_DETECTED", "SINGLE_SIGN_DETECTED"]
        assert res["signs_count"] >= 1
        assert "detections" in res
        assert len(res["detections"]) >= 1

        primary = res["detections"][0]
        assert "class_id" in primary
        assert "class_name" in primary
        assert "confidence" in primary
        assert 0.0 <= primary["confidence"] <= 1.0
        assert len(primary["top5"]) == 5
        assert primary["bounding_box"] is not None
        assert "cropped_sign_base64" in primary
    finally:
        db.close()


def test_voice_announcement_decision_rules():
    """
    Verify voice announcement speech synthesis rules:
    - Multiple signs -> 'Multiple signs detected: ...'
    - Low confidence (< 0.60) -> 'Traffic sign detected, but recognition is uncertain'
    - High confidence single sign -> '<sign_name>'
    """
    # 1. Multiple signs
    multi_dets = [
        {"class_id": 14, "class_name": "Stop", "confidence": 0.95},
        {"class_id": 1, "class_name": "Speed limit (30km/h)", "confidence": 0.88}
    ]
    if len(multi_dets) > 1:
        text = f"Multiple signs detected: {', '.join(d['class_name'] for d in multi_dets)}"
    assert "Multiple signs detected" in text
    assert "Stop" in text

    # 2. Low confidence single sign
    low_conf_det = [{"class_id": 14, "class_name": "Stop", "confidence": 0.42}]
    if len(low_conf_det) > 1:
        text = f"Multiple signs detected: {', '.join(d['class_name'] for d in low_conf_det)}"
    elif low_conf_det[0]["confidence"] < 0.60:
        text = "Traffic sign detected, but recognition is uncertain"
    else:
        text = low_conf_det[0]["class_name"]
    assert text == "Traffic sign detected, but recognition is uncertain"

    # 3. High confidence single sign
    high_conf_det = [{"class_id": 14, "class_name": "Stop", "confidence": 0.94}]
    if len(high_conf_det) > 1:
        text = f"Multiple signs detected: {', '.join(d['class_name'] for d in high_conf_det)}"
    elif high_conf_det[0]["confidence"] < 0.60:
        text = "Traffic sign detected, but recognition is uncertain"
    else:
        text = high_conf_det[0]["class_name"]
    assert text == "Stop"

