"""
Stage 1 Production Deployment Readiness Tests
Verifies:
- Health check endpoints (/health and /api/health) return HTTP 200
- JWT secret configuration fails safely in production when missing/weak
- Default dev account seeding is blocked in production
- CORS restricts production origins to explicit HTTPS domains (no wildcard)
- YOLO model loading in production mode does not depend on .venv-yolo
- Frontend pages use centralized getApiBaseUrl() for split-domain support
"""

import builtins
import os
import sys
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database.connection import Base, resolve_database_url
from database.models import User
import backend.auth as auth
import backend.main as main_module


def test_health_endpoints_return_200():
    client = TestClient(main_module.app)
    for path in ("/health", "/api/health"):
        resp = client.get(path)
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] in ("healthy", "degraded")
        assert body["database_connected"] is True
        assert body["model_loaded"] is True


def test_jwt_config_fails_safely_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        auth.get_jwt_secret_key()

    monkeypatch.setenv("JWT_SECRET_KEY", "too_short")
    with pytest.raises(RuntimeError, match="at least 16"):
        auth.get_jwt_secret_key()

    monkeypatch.setenv("JWT_SECRET_KEY", "prod_super_strong_secret_key_2026")
    assert auth.get_jwt_secret_key() == "prod_super_strong_secret_key_2026"


def test_production_account_seeding_safety(monkeypatch):
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine)

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("ADMIN_USERNAME", raising=False)
    monkeypatch.delenv("ADMIN_PASSWORD", raising=False)

    db = TestSession()
    try:
        # Must NOT seed admin123 or operator123 in production
        auth.seed_default_admin(db)
        assert db.query(User).count() == 0

        # Weak/default password must be rejected
        monkeypatch.setenv("ADMIN_USERNAME", "prodadmin")
        monkeypatch.setenv("ADMIN_PASSWORD", "admin123")
        with pytest.raises(RuntimeError, match="ADMIN_PASSWORD"):
            auth.seed_default_admin(db)

        # Strong explicit provisioning succeeds
        monkeypatch.setenv("ADMIN_PASSWORD", "StrongProdPass#2026!")
        auth.seed_default_admin(db)
        created = db.query(User).filter(User.username == "prodadmin").first()
        assert created is not None
        assert created.role == "admin"
        assert auth.verify_password("StrongProdPass#2026!", created.hashed_password)
    finally:
        db.close()


def test_cors_production_restrictions(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv(
        "CORS_ORIGINS",
        "*, http://insecure.example.com, https://traffic-sign-web.onrender.com/",
    )
    origins = main_module.get_cors_origins()
    assert origins == ["https://traffic-sign-web.onrender.com"]
    assert "*" not in origins

    monkeypatch.setenv("CORS_ORIGINS", "")
    assert main_module.get_cors_origins() == []


def test_yolo_loading_does_not_use_windows_venv_in_production(monkeypatch):
    """Simulate a clean production container where .venv-yolo fallback must not be used."""
    monkeypatch.setenv("ENVIRONMENT", "production")
    original_yolo = main_module.state.yolo_model
    original_path = list(sys.path)

    # Ensure no .venv-yolo path is injected in production when ultralytics is missing
    real_import = builtins.__import__

    def mock_import(name, *args, **kwargs):
        if name == "ultralytics":
            raise ImportError("Simulated missing ultralytics")
        return real_import(name, *args, **kwargs)

    try:
        main_module.state.yolo_model = None
        monkeypatch.setattr(builtins, "__import__", mock_import)
        main_module.load_yolo_model()
        assert main_module.state.yolo_model is None
        assert not any(".venv-yolo" in p for p in sys.path[len(original_path):])
    finally:
        main_module.state.yolo_model = original_yolo
        sys.path[:] = original_path


def test_deployment_configs_and_frontend_api_urls():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    with open(os.path.join(root, "requirements.txt"), encoding="utf-8") as f:
        reqs = f.read()
    assert "ultralytics" in reqs
    assert "psycopg2-binary" in reqs

    with open(os.path.join(root, "deployment", "Dockerfile.backend"), encoding="utf-8") as f:
        dockerfile = f.read()
    assert "ultralytics" in dockerfile

    with open(os.path.join(root, "render.yaml"), encoding="utf-8") as f:
        render_cfg = f.read()
    assert "JWT_SECRET_KEY" in render_cfg
    assert 'value: "*"' not in render_cfg
    assert "region: singapore" in render_cfg
    assert "runtime: static" in render_cfg
    assert "https://traffic-sign-backend.onrender.com" in render_cfg

    with open(os.path.join(root, "deployment", "Dockerfile.web"), encoding="utf-8") as f:
        dockerfile_web = f.read()
    assert "ARG VITE_API_URL" in dockerfile_web

    for rel_path in (
        os.path.join("web", "src", "pages", "BenchmarkPage.tsx"),
        os.path.join("web", "src", "pages", "LiveCameraPage.tsx"),
        os.path.join("web", "src", "pages", "DashboardPage.tsx"),
        os.path.join("web", "src", "pages", "DatasetPage.tsx"),
        os.path.join("web", "src", "components", "Navbar.tsx"),
    ):
        with open(os.path.join(root, rel_path), encoding="utf-8") as f:
            assert "getApiBaseUrl" in f.read(), f"Missing getApiBaseUrl in {rel_path}"


def test_database_url_fail_fast_in_production(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        resolve_database_url()

    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@host:5432/dbname")
    assert resolve_database_url() == "postgresql://user:pass@host:5432/dbname"

    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert resolve_database_url().startswith("sqlite:///")
