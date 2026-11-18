"""
Tests for Strict Traffic Sign Validation and Multi-Sign Detection Module.
Verifies:
1. Valid GTSRB signs are correctly recognized.
2. Non-traffic-sign objects (person, animal, car, building, food, scenery) return
   exactly: "It's not a traffic sign." and NO prediction or confidence score.
3. Blurry signs display an appropriate uncertainty message instead of saying
   it is not a traffic sign.
4. Multiple traffic signs in a single image are recognized separately.
"""

import os
import cv2
import numpy as np
import pytest
import torch

from ml.model import TrafficSignCNN
from ml.traffic_sign_validator import (
    detect_and_validate_all_signs,
    validate_and_classify_patch,
    compute_sign_color_metrics
)


@pytest.fixture(scope="module")
def model_and_refs():
    model = TrafficSignCNN()
    ckpt_path = "model_weights/active_model.pt"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()

    ref_path = "model_weights/reference_features.npy"
    refs = np.load(ref_path) if os.path.exists(ref_path) else None
    return model, refs


def test_valid_traffic_signs(model_and_refs):
    """Verifies that actual GTSRB signs are recognized."""
    model, refs = model_and_refs
    for class_id in [0, 1, 14, 25, 33, 40]:
        img_path = f"dataset/class_{class_id}.png"
        if not os.path.exists(img_path):
            continue
        bgr = cv2.imread(img_path)
        res = detect_and_validate_all_signs(bgr, model, refs)
        assert res["is_traffic_sign"] is True
        assert res["sign_detected"] is True
        assert res["predicted_class_id"] is not None
        assert res["confidence"] is not None
        assert res["confidence"] > 0.50


def test_non_traffic_signs_rejection(model_and_refs):
    """Verifies that non-traffic-sign objects display exactly 'It\'s not a traffic sign.'"""
    model, refs = model_and_refs

    non_signs = {}

    # 1. Person / face portrait
    face = np.zeros((100, 100, 3), dtype=np.uint8)
    face[:] = (180, 200, 230)
    cv2.circle(face, (35, 45), 6, (60, 40, 30), -1)
    cv2.circle(face, (65, 45), 6, (60, 40, 30), -1)
    cv2.ellipse(face, (50, 75), (20, 10), 0, 0, 180, (50, 50, 180), 3)
    non_signs["person"] = face

    # 2. Animal (fur pattern)
    animal = np.zeros((100, 100, 3), dtype=np.uint8)
    animal[:] = (45, 80, 120)
    noise = np.random.randint(-20, 20, (100, 100, 3), dtype=np.int16)
    non_signs["animal"] = np.clip(animal.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 3. Car / Vehicle
    car = np.zeros((100, 100, 3), dtype=np.uint8) + 140
    cv2.rectangle(car, (20, 40), (80, 75), (180, 180, 180), -1)
    cv2.circle(car, (35, 75), 10, (20, 20, 20), -1)
    cv2.circle(car, (65, 75), 10, (20, 20, 20), -1)
    non_signs["car"] = car

    # 4. Building / Architecture
    bldg = np.zeros((100, 100, 3), dtype=np.uint8)
    bldg[:] = (40, 40, 150)
    for r in range(10, 90, 25):
        for c in range(10, 90, 25):
            cv2.rectangle(bldg, (c, r), (c + 15, r + 15), (200, 220, 240), -1)
    non_signs["building"] = bldg

    # 5. Food (Pizza)
    food = np.zeros((100, 100, 3), dtype=np.uint8)
    food[:] = (80, 160, 220)
    cv2.circle(food, (30, 40), 12, (20, 20, 160), -1)
    non_signs["food"] = food

    # 6. Scenery (Sky + landscape)
    scene = np.zeros((100, 100, 3), dtype=np.uint8)
    scene[:50, :] = (235, 180, 100)
    scene[50:, :] = (50, 180, 50)
    non_signs["scenery"] = scene

    for name, img in non_signs.items():
        res = detect_and_validate_all_signs(img, model, refs)
        assert res["is_traffic_sign"] is False, f"{name} should not be recognized as a traffic sign"
        assert res["sign_detected"] is False
        assert res["message"] == "It's not a traffic sign."
        assert res["predicted_class_id"] is None, f"{name} should not have a predicted_class_id"
        assert res["confidence"] is None, f"{name} should not have a confidence score"


def test_blurry_sign_uncertainty(model_and_refs):
    """Verifies that heavily blurred sign yields an uncertainty message, not 'It's not a traffic sign.'"""
    model, refs = model_and_refs
    bgr = cv2.imread("dataset/class_14.png")
    blurred = cv2.GaussianBlur(bgr, (25, 25), 0)

    res = detect_and_validate_all_signs(blurred, model, refs)
    assert res["is_traffic_sign"] is True
    assert "blurry, unclear or partially visible" in res["message"]
    assert res["message"] != "It's not a traffic sign."


def test_multi_sign_scene_recognition(model_and_refs):
    """Verifies that an image with two signs recognizes both signs separately."""
    model, refs = model_and_refs
    scene = np.zeros((200, 400, 3), dtype=np.uint8) + 120
    sign1 = cv2.resize(cv2.imread("dataset/class_14.png"), (80, 80)) # Stop sign
    sign2 = cv2.resize(cv2.imread("dataset/class_1.png"), (80, 80))  # 30 km/h sign
    scene[60:140, 50:130] = sign1
    scene[60:140, 270:350] = sign2

    res = detect_and_validate_all_signs(scene, model, refs)
    assert res["is_traffic_sign"] is True
    assert res["signs_detected_count"] >= 2
    assert len(res["detections"]) >= 2

    class_ids = [d["predicted_class_id"] for d in res["detections"]]
    assert 14 in class_ids, "Stop sign (class 14) should be detected"
    assert 1 in class_ids, "Speed limit 30 (class 1) should be detected"
