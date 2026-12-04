"""Centralized Flask backend configuration loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_env() -> None:
    """Load .env without overriding variables already set by the process or tests."""
    for candidate in (PROJECT_ROOT / ".env", BACKEND_ROOT / ".env"):
        if candidate.exists():
            load_dotenv(candidate, override=False)


def resolve_backend_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (BACKEND_ROOT / path).resolve()


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if value.startswith("..") or value.startswith("./") or value.startswith(".\\"):
        return (BACKEND_ROOT / path).resolve()
    return (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    flask_env: str
    port: int
    secret_key: str
    jwt_secret_key: str
    jwt_expires_hours: int
    cors_origins: str
    mongodb_uri: str
    mongodb_db_name: str
    use_mongomock: bool
    require_model: bool
    model_artifacts_dir: str
    evaluation_results_path: str
    split_summary_path: str
    audit_summary_path: str
    resolution_shortcut_path: str
    confidence_threshold: float
    max_upload_mb: int
    image_storage_dir: str
    enable_rate_limit: bool
    admin_name: str
    admin_email: str
    admin_password: str


def load_settings() -> Settings:
    load_env()
    return Settings(
        flask_env=os.environ.get("FLASK_ENV", "development"),
        port=int(os.environ.get("PORT", "5000")),
        secret_key=os.environ.get("SECRET_KEY", "dev-secret-key-change-me"),
        jwt_secret_key=os.environ.get("JWT_SECRET_KEY", "dev-jwt-secret-change-me"),
        jwt_expires_hours=int(os.environ.get("JWT_ACCESS_TOKEN_EXPIRES_HOURS", "24")),
        cors_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173"),
        mongodb_uri=os.environ.get("MONGODB_URI", ""),
        mongodb_db_name=os.environ.get("MONGODB_DB_NAME", "dental_screening"),
        use_mongomock=_as_bool(os.environ.get("USE_MONGOMOCK"), False),
        require_model=_as_bool(os.environ.get("REQUIRE_MODEL"), True),
        model_artifacts_dir=os.environ.get("MODEL_ARTIFACTS_DIR", "../ai/checkpoints/deployed"),
        evaluation_results_path=os.environ.get(
            "EVALUATION_RESULTS_PATH", "../ai/evaluation/results.json"
        ),
        split_summary_path=os.environ.get("SPLIT_SUMMARY_PATH", "../ai/splits/split_summary.json"),
        audit_summary_path=os.environ.get("AUDIT_SUMMARY_PATH", "../ai/evaluation/audit_summary.json"),
        resolution_shortcut_path=os.environ.get(
            "RESOLUTION_SHORTCUT_PATH", "../ai/evaluation/resolution_shortcut.json"
        ),
        confidence_threshold=float(os.environ.get("CONFIDENCE_THRESHOLD", "0.60")),
        max_upload_mb=int(os.environ.get("MAX_UPLOAD_MB", "5")),
        image_storage_dir=os.environ.get("IMAGE_STORAGE_DIR", "./storage/images"),
        enable_rate_limit=_as_bool(os.environ.get("ENABLE_RATE_LIMIT"), True),
        admin_name=os.environ.get("ADMIN_NAME", "System Administrator"),
        admin_email=os.environ.get("ADMIN_EMAIL", ""),
        admin_password=os.environ.get("ADMIN_PASSWORD", ""),
    )
