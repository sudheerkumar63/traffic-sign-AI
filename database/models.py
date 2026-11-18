"""
SQLAlchemy ORM Data Models
Implements tables for:
- Users (authentication, credentials, RBAC)
- Predictions (inference records, metrics, quality)
- ModelVersions (checkpoints, active status)
- DriftEvents (KS, MMD telemetry)
- DegradationAlerts (entropy, confidence alerts)
- AdaptationJobs (fine-tuning runs)
- SafetyVerifications (multi-condition test outcomes)
- ConnectionTestLogs (system health history)
"""

import datetime
from sqlalchemy import Column, Integer, Float, String, Boolean, DateTime, Text
from database.connection import Base

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, index=True, nullable=False)
    email = Column(String(128), unique=True, index=True, nullable=False)
    hashed_password = Column(String(256), nullable=False)
    role = Column(String(32), default="operator")  # "admin", "operator", "analyst"
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

class PredictionRecord(Base):
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    source = Column(String(32), default="upload")  # "upload", "camera", "simulator"
    predicted_class_id = Column(Integer, nullable=False)
    predicted_class_name = Column(String(128), nullable=False)
    category = Column(String(64), default="General")
    confidence = Column(Float, nullable=False)
    entropy = Column(Float, default=0.0)
    margin = Column(Float, default=0.0)
    latency_ms = Column(Float, default=0.0)
    enhanced_applied = Column(Boolean, default=False)
    image_quality_score = Column(Float, default=100.0)
    blur_variance = Column(Float, default=0.0)
    brightness_mean = Column(Float, default=128.0)
    contrast_std = Column(Float, default=50.0)
    fog_score = Column(Float, default=0.0)
    noise_sigma = Column(Float, default=0.0)
    weather_condition = Column(String(64), default="Unknown")
    top5_json = Column(Text, default="[]")

class ModelVersion(Base):
    __tablename__ = "model_versions"
    
    id = Column(Integer, primary_key=True, index=True)
    version_tag = Column(String(64), unique=True, nullable=False)
    filename = Column(String(128), nullable=False)
    is_active = Column(Boolean, default=False)
    clear_accuracy = Column(Float, default=0.0)
    adverse_accuracy = Column(Float, default=0.0)
    status = Column(String(32), default="candidate")  # "approved", "active", "candidate", "rolled_back"
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    notes = Column(Text, default="")

class DriftEvent(Base):
    __tablename__ = "drift_events"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    sample_count = Column(Integer, default=0)
    mmd_value = Column(Float, default=0.0)
    ks_drift_ratio = Column(Float, default=0.0)
    severity = Column(String(32), default="Normal")  # "Normal", "Moderate Drift", "Severe Drift"
    is_alert = Column(Boolean, default=False)
    details_json = Column(Text, default="{}")

class DegradationAlert(Base):
    __tablename__ = "degradation_alerts"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    avg_confidence = Column(Float, default=0.0)
    avg_entropy = Column(Float, default=0.0)
    avg_margin = Column(Float, default=0.0)
    severity = Column(String(32), default="WARNING")  # "WARNING", "CRITICAL"
    reasons_json = Column(Text, default="[]")

class AdaptationJob(Base):
    __tablename__ = "adaptation_jobs"
    
    id = Column(Integer, primary_key=True, index=True)
    job_tag = Column(String(64), unique=True, nullable=False)
    triggered_at = Column(DateTime, default=datetime.datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    status = Column(String(32), default="running")  # "running", "completed", "failed"
    baseline_version = Column(String(64), default="v1.0.0-baseline")
    candidate_version = Column(String(64), default="")
    epochs = Column(Integer, default=3)
    final_loss = Column(Float, default=0.0)
    candidate_clear_acc = Column(Float, default=0.0)
    regression_pct = Column(Float, default=0.0)
    is_approved = Column(Boolean, default=False)
    logs_json = Column(Text, default="[]")

class SafetyVerification(Base):
    __tablename__ = "safety_verifications"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    model_version = Column(String(64), nullable=False)
    overall_passed = Column(Boolean, default=False)
    clear_accuracy = Column(Float, default=0.0)
    clear_regression = Column(Float, default=0.0)
    avg_adverse_acc = Column(Float, default=0.0)
    decision = Column(String(32), default="pending")  # "pending", "approved", "rejected", "rolled_back"
    suite_results_json = Column(Text, default="{}")
    criteria_json = Column(Text, default="[]")

class ConnectionTestLog(Base):
    __tablename__ = "connection_test_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow, index=True)
    backend_online = Column(Boolean, default=True)
    db_status = Column(Boolean, default=True)
    model_loaded = Column(Boolean, default=True)
    weather_status = Column(Boolean, default=True)
    ws_status = Column(Boolean, default=True)
    latency_ms = Column(Float, default=0.0)
    details_json = Column(Text, default="{}")
