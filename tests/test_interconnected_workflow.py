"""
End-to-End Interconnected Workflow Integration Tests.
Validates:
1. Complete image upload recognition pipeline with dual-branch real predictions.
2. Live camera frame detection, ROI extraction, and automated DB record persistence.
3. Degradation monitoring and alert generation into shared database.
4. History endpoint consistency and analytics summary updates.
5. Meteorological weather and computer vision correlation telemetry.
6. System connection diagnostic health checks and connection log persistence.
"""

import os
import json
import time
import pytest
import numpy as np
import cv2
import torch
from PIL import Image

from database.connection import init_db, SessionLocal
from database.models import (
    PredictionRecord, DegradationAlert, DriftEvent, ConnectionTestLog
)
from backend.main import (
    process_prediction_pipeline, process_camera_frame, get_prediction_history,
    get_analytics_summary, get_weather, get_drift_status, evaluate_drift_now,
    get_degradation_alerts, test_all_connections as api_test_all_connections, state, load_active_model,
    PredictJsonRequest
)
from ml.enhancement import pil_to_base64
from ml.dataset import draw_traffic_sign


@pytest.fixture(scope="module", autouse=True)
def setup_module():
    init_db()
    load_active_model()


def get_test_db():
    return SessionLocal()


def test_complete_upload_to_dashboard_workflow():
    """
    Test End-to-End:
    1. Upload degraded sign image
    2. Quality assessment + dual-branch inference (Original + Restored)
    3. Storage in database (PredictionRecord)
    4. Retrieval via /api/history
    5. Analytics summary reflection via /api/analytics/summary
    """
    db = get_test_db()
    try:
        initial_history = get_prediction_history(limit=1, db=db)
        initial_total = initial_history["total"]

        # Generate a degraded Yield sign (Class 13)
        sign_img = draw_traffic_sign(class_id=13, size=96)
        bgr = cv2.cvtColor(np.array(sign_img), cv2.COLOR_RGB2BGR)
        blurred = cv2.GaussianBlur(bgr, (5, 5), 1.8)

        # 1. Execute prediction pipeline
        res = process_prediction_pipeline(
            blurred,
            enhance_requested=True,
            source="test_upload_suite",
            db=db
        )

        assert res["status"] == "SUCCESS"
        assert "original_prediction" in res
        assert "enhanced_prediction" in res
        assert "prediction_comparison" in res
        assert "image_quality" in res

        orig_p = res["original_prediction"]
        enh_p = res["enhanced_prediction"]

        # Ensure genuine unboosted confidences
        assert 0.0 <= orig_p["confidence"] <= 1.0
        assert 0.0 <= enh_p["confidence"] <= 1.0
        assert len(orig_p["top5"]) == 5
        assert len(enh_p["top5"]) == 5

        # 2. Check persistence in shared DB
        history = get_prediction_history(limit=5, source="test_upload_suite", db=db)
        assert history["total"] >= 1
        latest = history["records"][0]
        assert latest["source"] == "test_upload_suite"
        assert latest["predicted_class_id"] == orig_p["class_id"]
        assert latest["confidence"] == orig_p["confidence"]
        assert latest["enhanced_applied"] is True

        # 3. Check analytics update
        analytics = get_analytics_summary(db=db)
        assert analytics["total_images_processed"] >= initial_total + 1
        assert 0.0 <= analytics["avg_confidence"] <= 1.0

    finally:
        db.close()


def test_camera_detection_and_shared_db_storage():
    """
    Test Camera Workflow:
    1. Send camera frame containing a traffic sign
    2. ROI is localized and cropped
    3. TrafficSignCNN classifies cropped sign
    4. PredictionRecord is saved to shared DB with source="camera"
    5. Record appears in history query
    """
    db = get_test_db()
    try:
        # Create a frame with Stop sign (Class 14) placed on background
        stop_img = draw_traffic_sign(class_id=14, size=110)
        stop_bgr = cv2.cvtColor(np.array(stop_img), cv2.COLOR_RGB2BGR)

        cam_frame = np.full((480, 640, 3), 115, dtype=np.uint8)
        cam_frame[160:270, 240:350] = stop_bgr

        b64 = pil_to_base64(Image.fromarray(cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)))
        req = PredictJsonRequest(image_base64=b64, source="test_camera_stream")

        res = process_camera_frame(req, db)
        assert res["status"] == "PROCESSED"
        assert res["sign_detected"] is True
        assert res["bounding_box"] is not None
        assert res["prediction"] is not None
        assert res["prediction"]["class_id"] == 14

        # Verify saved in shared DB
        records = db.query(PredictionRecord).filter(PredictionRecord.source == "test_camera_stream").all()
        assert len(records) >= 1
        latest_cam = records[-1]
        assert latest_cam.predicted_class_id == 14
        assert latest_cam.source == "test_camera_stream"
        assert latest_cam.weather_condition is not None
    finally:
        db.close()


def test_weather_and_vision_cross_correlation():
    """
    Test Meteorological Weather & Computer Vision Correlation:
    1. Fetch weather via /api/weather
    2. Combines Open-Meteo external conditions with camera environmental stats
    3. Evaluates weather_vs_vision_correlation
    """
    weather_resp = get_weather(latitude=50.1109, longitude=8.6821, location_name="Frankfurt (GTSRB Region)")
    assert "external_weather" in weather_resp
    assert "camera_environmental_analysis" in weather_resp
    assert "weather_vs_vision_correlation" in weather_resp

    corr = weather_resp["weather_vs_vision_correlation"]
    assert "status" in corr
    assert "description" in corr
    assert isinstance(corr["external_adverse"], bool)
    assert isinstance(corr["vision_degraded"], bool)


def test_system_connection_diagnostics_logging():
    """
    Test Health & Connection Diagnostics:
    1. Call /api/system/test-connections
    2. Verifies backend, database, PyTorch model, and weather service
    3. Confirms log is written to connection_test_logs table
    """
    db = get_test_db()
    try:
        diag = api_test_all_connections(db=db)
        assert diag["status"] == "COMPLETED"
        assert "components" in diag
        assert diag["components"]["backend"]["online"] is True
        assert diag["components"]["database"]["connected"] is True
        assert diag["components"]["model"]["loaded"] is True

        # Check DB log entry
        log_entry = db.query(ConnectionTestLog).order_by(ConnectionTestLog.timestamp.desc()).first()
        assert log_entry is not None
        assert log_entry.backend_online is True
        assert log_entry.db_status is True
        assert log_entry.model_loaded is True
    finally:
        db.close()


def test_drift_and_degradation_alert_flow():
    """
    Test Drift & Degradation Alert Flow:
    1. Injects degraded predictions
    2. DegradationMonitor raises alert
    3. Alert is synchronized to DegradationAlert DB table
    4. get_degradation_alerts returns persisted alert
    """
    db = get_test_db()
    try:
        # Reset degradation monitor histories to isolate test from prior tests
        state.degradation_monitor.confidence_history.clear()
        state.degradation_monitor.entropy_history.clear()
        state.degradation_monitor.margin_history.clear()
        state.degradation_monitor.alerts.clear()

        # Trigger degradation monitor with low confidences and high entropies
        for _ in range(12):
            state.degradation_monitor.record_prediction(confidence=0.40, entropy=2.30, margin=0.08)

        status = state.degradation_monitor.get_status()
        assert status["is_degraded"] is True

        # Fetch alerts via endpoint (which also synchronizes to DB)
        alerts = get_degradation_alerts(db=db)
        assert len(alerts) > 0
        latest_alert = alerts[0]
        assert latest_alert["severity"] in ["WARNING", "CRITICAL"]
        assert latest_alert["avg_confidence"] < 0.65
    finally:
        db.close()
