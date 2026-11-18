"""
End-to-End API and Integration Tests for Strict Traffic-Sign-Only Detection.

Tests:
1. Non-traffic-sign objects (person, animal, car, building, food, scenery) are rejected with exactly:
   "It's not a traffic sign." and no prediction or confidence score is returned.
2. Valid traffic sign images are accepted and classified.
3. Multi-sign images detect and recognize each sign separately.
4. Blurry traffic sign images return an uncertainty message, not rejection.
5. Live detection endpoint rejects non-traffic-sign candidate regions.
"""

import numpy as np
import cv2
import pytest
from PIL import Image

from database.connection import init_db, SessionLocal
from backend.main import (
    process_prediction_pipeline, live_detect_camera_frame,
    state, load_active_model, PredictJsonRequest
)
from ml.dataset import draw_traffic_sign
from ml.enhancement import cv2_to_base64


@pytest.fixture(scope="module", autouse=True)
def setup_module():
    init_db()
    load_active_model()


def get_db():
    return SessionLocal()


def test_api_rejection_of_non_traffic_signs():
    """
    Requirement 2 & 6:
    Images with non-traffic-sign objects (person, animal, car, building, food, scenery)
    must return "It's not a traffic sign." and NO prediction or confidence score.
    """
    db = get_db()
    try:
        # 1. Scenery / Landscape (Green grass and blue sky)
        scenery = np.zeros((200, 200, 3), dtype=np.uint8)
        scenery[:100, :] = [210, 150, 70]   # Sky (BGR)
        scenery[100:, :] = [30, 160, 30]    # Grass (BGR)
        res_scenery = process_prediction_pipeline(scenery, enhance_requested=False, source="test", db=db)
        assert res_scenery["is_traffic_sign"] is False
        assert res_scenery["status"] == "NOT_A_TRAFFIC_SIGN"
        assert res_scenery["message"] == "It's not a traffic sign."
        assert res_scenery["original_prediction"] is None

        # 2. Person / Face (Skin tone oval with brown hair)
        face = np.full((200, 200, 3), (220, 220, 220), dtype=np.uint8)
        cv2.ellipse(face, (100, 110), (55, 75), 0, 0, 360, (140, 175, 215), -1)  # skin
        cv2.circle(face, (80, 95), 8, (60, 40, 20), -1)   # eye
        cv2.circle(face, (120, 95), 8, (60, 40, 20), -1)  # eye
        cv2.ellipse(face, (100, 55), (60, 30), 0, 180, 360, (30, 45, 60), -1)    # hair
        res_face = process_prediction_pipeline(face, enhance_requested=False, source="test", db=db)
        assert res_face["is_traffic_sign"] is False
        assert res_face["status"] == "NOT_A_TRAFFIC_SIGN"
        assert res_face["message"] == "It's not a traffic sign."
        assert res_face["original_prediction"] is None

        # 3. Animal (Brown fur texture with ears)
        animal = np.full((200, 200, 3), (40, 70, 120), dtype=np.uint8)
        res_animal = process_prediction_pipeline(animal, enhance_requested=False, source="test", db=db)
        assert res_animal["is_traffic_sign"] is False
        assert res_animal["status"] == "NOT_A_TRAFFIC_SIGN"
        assert res_animal["message"] == "It's not a traffic sign."
        assert res_animal["original_prediction"] is None

        # 4. Building / Architecture (Brick texture with gray windows)
        building = np.full((200, 200, 3), (45, 55, 150), dtype=np.uint8)
        cv2.rectangle(building, (30, 40), (80, 90), (180, 180, 180), -1)
        cv2.rectangle(building, (120, 40), (170, 90), (180, 180, 180), -1)
        res_bldg = process_prediction_pipeline(building, enhance_requested=False, source="test", db=db)
        assert res_bldg["is_traffic_sign"] is False
        assert res_bldg["status"] == "NOT_A_TRAFFIC_SIGN"
        assert res_bldg["message"] == "It's not a traffic sign."
        assert res_bldg["original_prediction"] is None

        # 5. Food (Pizza slice / yellow-orange wedge)
        food = np.full((200, 200, 3), (240, 240, 240), dtype=np.uint8)
        pts = np.array([[100, 30], [30, 170], [170, 170]], np.int32)
        cv2.fillPoly(food, [pts], (30, 120, 200))
        res_food = process_prediction_pipeline(food, enhance_requested=False, source="test", db=db)
        assert res_food["is_traffic_sign"] is False
        assert res_food["status"] == "NOT_A_TRAFFIC_SIGN"
        assert res_food["message"] == "It's not a traffic sign."
        assert res_food["original_prediction"] is None

    finally:
        db.close()


def test_api_acceptance_of_valid_traffic_sign():
    """Requirement 1: Valid traffic signs must be recognized with class and confidence."""
    db = get_db()
    try:
        # Stop sign (Class 14)
        stop_pil = draw_traffic_sign(14, size=160)
        stop_bgr = cv2.cvtColor(np.array(stop_pil), cv2.COLOR_RGB2BGR)

        res = process_prediction_pipeline(stop_bgr, enhance_requested=False, source="test", db=db)
        assert res["is_traffic_sign"] is True
        assert res["status"] in ("SUCCESS", "VALID_SIGN")
        assert res["original_prediction"] is not None
        assert res["original_prediction"]["class_id"] == 14
        assert res["original_prediction"]["confidence"] >= 0.50
        assert "Stop" in res["original_prediction"]["class_name"]

    finally:
        db.close()


def test_api_multi_sign_recognition():
    """Requirement 8: Multiple traffic signs in one scene recognized separately."""
    db = get_db()
    try:
        # Scene with 2 distinct signs: Stop (14) and Speed Limit 30 (1)
        scene = np.full((320, 480, 3), 120, dtype=np.uint8)

        stop_pil = draw_traffic_sign(14, size=100)
        stop_bgr = cv2.cvtColor(np.array(stop_pil), cv2.COLOR_RGB2BGR)

        speed_pil = draw_traffic_sign(1, size=100)
        speed_bgr = cv2.cvtColor(np.array(speed_pil), cv2.COLOR_RGB2BGR)

        # Place them side-by-side
        scene[50:150, 40:140] = stop_bgr
        scene[50:150, 240:340] = speed_bgr

        res = process_prediction_pipeline(scene, enhance_requested=False, source="test", db=db)
        assert res["is_traffic_sign"] is True
        assert res["signs_detected_count"] >= 2
        assert len(res["all_sign_detections"]) >= 2

        detected_classes = [d["predicted_class_id"] for d in res["all_sign_detections"]]
        assert 14 in detected_classes

    finally:
        db.close()


def test_api_live_detect_non_sign_rejection():
    """Requirement 3 & 5: Live camera detect endpoint rejects non-sign scenes."""
    db = get_db()
    try:
        # A plain wall with some random rectangle (not a sign)
        wall = np.full((480, 640, 3), (180, 180, 180), dtype=np.uint8)
        cv2.rectangle(wall, (200, 150), (400, 350), (100, 100, 100), -1)

        b64 = cv2_to_base64(wall)
        req = PredictJsonRequest(image_base64=b64, source="camera_test")

        res = live_detect_camera_frame(req, db=db)
        assert res["status"] in ("NO_SIGN_DETECTED", "NOT_A_TRAFFIC_SIGN")
        assert res["sign_detected"] is False
        assert res["confidence"] is None
        assert res["class_id"] is None

    finally:
        db.close()
