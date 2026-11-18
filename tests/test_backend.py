"""
Comprehensive Backend Functional Integration Tests
Tests:
- API health and real system connection verification
- Authentication workflows (login, profile, token validation)
- Traffic sign prediction with full 43-class probabilities, entropy, and margins
- Image enhancement pipeline (4-view outputs & quality assessment)
- Environmental drift simulation (rain, fog, blur, glare, presets)
- Weather data retrieval (Open-Meteo & camera analysis)
- Statistical drift detection (KS test, MMD)
- Model degradation monitoring
- Safety verification multi-condition suite
- Dataset catalog and class taxonomies
- Analytics summary and trends
"""

import os
import json
import numpy as np
import cv2
from PIL import Image

from database.connection import init_db, SessionLocal
from backend.main import (
    health_check, test_all_connections as api_test_all_connections, register_user, login_user, 
    predict_image_json, enhance_image_endpoint, simulate_environmental_drift,
    get_weather, get_drift_status, evaluate_drift_now, get_degradation_status,
    get_all_classes, get_analytics_summary, run_safety_verification,
    get_dataset_stats, get_dataset_verification, process_camera_frame,
    RegisterRequest, LoginRequest, PredictJsonRequest, SimulationRequest
)
from ml.enhancement import cv2_to_base64, pil_to_base64
from ml.dataset import draw_traffic_sign

def get_test_db():
    return SessionLocal()

def test_health_endpoint():
    db = get_test_db()
    try:
        data = health_check(db)
        assert data["status"] in ["healthy", "degraded"]
        assert data["database_connected"] is True
        assert data["model_loaded"] is True
        assert "active_model_version" in data
    finally:
        db.close()

def test_system_test_connections():
    """Requirement 13: Dedicated Backend Connection Testing."""
    db = get_test_db()
    try:
        data = api_test_all_connections(db)
        assert data["status"] == "COMPLETED"
        assert "components" in data
        assert data["components"]["backend"]["online"] is True
        assert data["components"]["database"]["connected"] is True
        assert data["components"]["model"]["loaded"] is True
        assert "weather_api" in data["components"]
        assert data["latency_ms"] >= 0
    finally:
        db.close()

def test_authentication_workflow():
    db = get_test_db()
    try:
        # Login with seeded admin
        req = LoginRequest(username="admin", password="admin123")
        res = login_user(req, db)
        assert "token" in res
        assert res["user"]["username"] == "admin"
        assert res["user"]["role"] == "admin"
    finally:
        db.close()

def test_prediction_pipeline():
    db = get_test_db()
    try:
        # Draw a synthetic STOP sign (Class 14)
        sign_pil = draw_traffic_sign(14, size=64)
        bgr = cv2.cvtColor(np.array(sign_pil), cv2.COLOR_RGB2BGR)
        b64 = cv2_to_base64(bgr)
        
        req = PredictJsonRequest(image_base64=b64, enhance=True, source="test_suite")
        data = predict_image_json(req, db)
        assert data["status"] == "SUCCESS"
        assert "original_image_base64" in data
        assert "enhanced_image_base64" in data
        assert "image_quality" in data
        assert "original_prediction" in data
        
        orig_pred = data["original_prediction"]
        assert "class_id" in orig_pred
        assert "confidence" in orig_pred
        assert "entropy" in orig_pred
        assert "margin" in orig_pred
        assert len(orig_pred["top5"]) == 5
        assert len(orig_pred["all_probabilities"]) == 43
    finally:
        db.close()

def test_image_enhancement_standalone():
    # Draw Speed Limit 50 (Class 2) and add artificial blur
    sign_pil = draw_traffic_sign(2, size=64)
    bgr = cv2.cvtColor(np.array(sign_pil), cv2.COLOR_RGB2BGR)
    blurred = cv2.GaussianBlur(bgr, (7, 7), 2.5)
    b64 = cv2_to_base64(blurred)
    
    data = enhance_image_endpoint(file=None, image_base64=b64)
    assert data["status"] == "ENHANCED"
    assert "original_quality" in data
    assert "enhanced_quality" in data
    assert len(data["pipeline_steps"]) > 0

def test_environmental_simulator():
    sign_pil = draw_traffic_sign(13, size=64)  # Yield sign
    bgr = cv2.cvtColor(np.array(sign_pil), cv2.COLOR_RGB2BGR)
    b64 = cv2_to_base64(bgr)
    
    req = SimulationRequest(image_base64=b64, preset="heavy_rain")
    data = simulate_environmental_drift(req)
    assert data["status"] == "SIMULATION_COMPLETED"
    assert "modified_image_base64" in data
    assert "degradation_impact" in data
    assert "confidence_drop" in data["degradation_impact"]

def test_weather_and_environmental_data():
    data = get_weather(50.1109, 8.6821, "Frankfurt (GTSRB Region)")
    assert "external_weather" in data
    assert "camera_environmental_analysis" in data
    assert "conditions" in data["external_weather"]

def test_statistical_drift_detection():
    db = get_test_db()
    try:
        data = get_drift_status()
        assert data["status"] == "SUCCESS"
        assert "drift_evaluation" in data
        assert "reference_initialized" in data
        
        eval_data = evaluate_drift_now(db)
        assert "status" in eval_data
    finally:
        db.close()

def test_model_degradation_status():
    data = get_degradation_status()
    assert "is_degraded" in data
    assert "current_metrics" in data
    assert "thresholds" in data

def test_dataset_classes_catalog():
    classes = get_all_classes()
    assert len(classes) == 43
    assert classes[14]["name"] == "Stop"
    assert classes[13]["name"] == "Yield"

def test_analytics_summary():
    db = get_test_db()
    try:
        data = get_analytics_summary(db)
        assert "total_images_processed" in data
        assert "avg_confidence" in data
    finally:
        db.close()

def test_safety_verification():
    db = get_test_db()
    try:
        res = run_safety_verification(db=db)
        assert "status" in res
        assert "acceptance_criteria" in res
        assert "suite_results" in res
    finally:
        db.close()

def test_dataset_stats_and_verification():
    stats = get_dataset_stats()
    assert "total_classes" in stats
    assert stats["total_classes"] == 43
    assert "suites" in stats
    
    verif = get_dataset_verification()
    assert "training_set" in verif
    assert "test_set" in verif
    assert verif["total_classes"] == 43

def test_camera_frame_processing_endpoint():
    db = get_test_db()
    try:
        sign = draw_traffic_sign(class_id=14, size=96)
        b64 = pil_to_base64(sign)
        req = PredictJsonRequest(image_base64=b64, source="camera")
        res = process_camera_frame(req, db)
        assert res["status"] == "PROCESSED"
        assert "latency_ms" in res
        assert "image_quality" in res
        assert "prediction" in res
        pred = res["prediction"]
        assert "class_id" in pred
        assert "class_name" in pred
        assert "confidence" in pred
        assert "top5" in pred
        assert len(pred["top5"]) == 5
    finally:
        db.close()

def test_official_unseen_evaluation_report():
    eval_file = "model_weights/official_test_evaluation.json"
    assert os.path.exists(eval_file), "official_test_evaluation.json must exist"
    with open(eval_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_test_images"] == 12630
    assert data["overall_metrics"]["top1_accuracy"] >= 0.95
    assert data["overall_metrics"]["top5_accuracy"] >= 0.99
    assert len(data["per_class_metrics"]) == 43

def test_clear_signs_43_benchmark_report():
    clear_file = "model_weights/clear_43_classes_test.json"
    assert os.path.exists(clear_file), "clear_43_classes_test.json must exist"
    with open(clear_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["total_classes_tested"] == 43
    assert data["correct_classes"] >= 40
    assert data["accuracy_percentage"] >= 95.0
