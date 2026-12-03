"""
Database Connection & Session Factory
Supports SQLite (zero-config local dev) and PostgreSQL (production).
Reads DATABASE_URL from environment with fallback to local SQLite.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

DB_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SQLITE_PATH = os.path.join(DB_DIR, "traffic_monitor.db")


def resolve_database_url() -> str:
    """Resolve DATABASE_URL; require explicit configuration in production."""
    env = os.getenv("ENVIRONMENT", "development").strip().lower()
    raw_url = os.getenv("DATABASE_URL", "").strip()
    if raw_url:
        # Fix for cloud providers (Railway, Render, Supabase) using legacy postgres:// scheme
        if raw_url.startswith("postgres://"):
            return raw_url.replace("postgres://", "postgresql://", 1)
        return raw_url
    if env == "production":
        raise RuntimeError(
            "DATABASE_URL environment variable is required in production. "
            "Silent SQLite fallback is disabled."
        )
    return f"sqlite:///{DEFAULT_SQLITE_PATH}"


DATABASE_URL = resolve_database_url()

# SQLite specific connect args
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def init_db():
    Base.metadata.create_all(bind=engine)
