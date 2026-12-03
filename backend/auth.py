"""
Authentication & Role-Based Access Control (RBAC)
Supports:
- Password hashing with PBKDF2/SHA256 (standard library guaranteed compatibility)
- JWT Token issuance and verification
- Roles: "admin", "operator", "analyst"
- Default admin bootstrapping (admin / admin123)
"""

import os
import time
import secrets
import hashlib
import hmac
import jwt
from typing import Optional, Dict, Any
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from database.connection import get_db
from database.models import User

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_SECONDS = 86400 * 7  # 7 days
_DEV_EPHEMERAL_SECRET = secrets.token_hex(32)
_DISALLOWED_DEFAULT_PASSWORDS = {"admin123", "operator123", "password", "123456", "admin"}


def is_production_env() -> bool:
    return os.getenv("ENVIRONMENT", "development").strip().lower() == "production"


def get_jwt_secret_key() -> str:
    """Resolve JWT signing key; require explicit strong secret in production."""
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if secret:
        if is_production_env() and len(secret) < 16:
            raise RuntimeError(
                "JWT_SECRET_KEY must be at least 16 characters in production."
            )
        return secret
    if is_production_env():
        raise RuntimeError(
            "JWT_SECRET_KEY environment variable is required in production."
        )
    return _DEV_EPHEMERAL_SECRET


# Fail fast at startup in production if JWT_SECRET_KEY is missing or weak
SECRET_KEY = get_jwt_secret_key()

security = HTTPBearer(auto_error=False)

def hash_password(password: str) -> str:
    """Hash password using PBKDF2-HMAC-SHA256 with salt."""
    salt = os.urandom(16).hex()
    key = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100000)
    return f"{salt}${key.hex()}"

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password against salt$hash string."""
    try:
        salt, key_hex = hashed_password.split("$")
        check_key = hashlib.pbkdf2_hmac("sha256", plain_password.encode("utf-8"), salt.encode("utf-8"), 100000)
        return hmac.compare_digest(check_key.hex(), key_hex)
    except Exception:
        return False

def create_access_token(data: dict, expires_delta: Optional[int] = None) -> str:
    to_encode = data.copy()
    expire = time.time() + (expires_delta if expires_delta else ACCESS_TOKEN_EXPIRE_SECONDS)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, get_jwt_secret_key(), algorithm=ALGORITHM)

def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
    db: Session = Depends(get_db)
) -> Optional[User]:
    if not credentials:
        return None
    token = credentials.credentials
    try:
        payload = jwt.decode(token, get_jwt_secret_key(), algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            return None
    except Exception:
        return None
        
    user = db.query(User).filter(User.username == username).first()
    return user

def require_auth(current_user: Optional[User] = Depends(get_current_user)) -> User:
    if not current_user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"}
        )
    return current_user

def require_admin(current_user: User = Depends(require_auth)) -> User:
    if current_user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator privileges required for this operation."
        )
    return current_user

def seed_default_admin(db: Session):
    """Seed accounts safely: dev defaults locally, explicit env-provisioned admin in production."""
    if is_production_env():
        admin_username = os.getenv("ADMIN_USERNAME", "").strip()
        admin_password = os.getenv("ADMIN_PASSWORD", "")
        admin_email = os.getenv("ADMIN_EMAIL", "admin@trafficsign.ai").strip()

        if not admin_username or not admin_password:
            print("[Auth] Production mode: skipping default dev account seeding.")
            return

        if len(admin_password) < 12 or admin_password.lower() in _DISALLOWED_DEFAULT_PASSWORDS:
            raise RuntimeError(
                "ADMIN_PASSWORD in production must be at least 12 characters and not a default password."
            )

        existing = db.query(User).filter(User.username == admin_username).first()
        if not existing:
            db.add(User(
                username=admin_username,
                email=admin_email,
                hashed_password=hash_password(admin_password),
                role="admin",
                is_active=True
            ))
            db.commit()
            print(f"[Auth] Provisioned production admin account '{admin_username}'.")
        return

    admin_user = db.query(User).filter(User.username == "admin").first()
    if not admin_user:
        admin = User(
            username="admin",
            email="admin@trafficsign.ai",
            hashed_password=hash_password("admin123"),
            role="admin",
            is_active=True
        )
        db.add(admin)
        
    operator_user = db.query(User).filter(User.username == "operator").first()
    if not operator_user:
        op = User(
            username="operator",
            email="operator@trafficsign.ai",
            hashed_password=hash_password("operator123"),
            role="operator",
            is_active=True
        )
        db.add(op)
    db.commit()
