"""API tests use an in-memory database and do not load model weights."""
from __future__ import annotations

import io

import pytest
from PIL import Image

from app import create_app
from app.config.settings import Settings
from app.services.security import hash_password
from app.services.database import utcnow


@pytest.fixture()
def settings(tmp_path) -> Settings:
    return Settings(
        flask_env="testing",
        port=5000,
        secret_key="test-secret",
        jwt_secret_key="test-jwt-secret",
        jwt_expires_hours=2,
        cors_origins="http://localhost:5173",
        mongodb_uri="",
        mongodb_db_name="dental_screening_test",
        use_mongomock=True,
        require_model=False,
        model_artifacts_dir="../ai/checkpoints/deployed",
        evaluation_results_path="../ai/evaluation/results.json",
        split_summary_path="../ai/splits/split_summary.json",
        audit_summary_path="../ai/evaluation/audit_summary.json",
        resolution_shortcut_path="../ai/evaluation/resolution_shortcut.json",
        confidence_threshold=0.60,
        max_upload_mb=5,
        image_storage_dir=str(tmp_path / "images"),
        enable_rate_limit=False,
        admin_name="Admin",
        admin_email="admin@example.com",
        admin_password="AdminPass123",
    )


@pytest.fixture()
def app(settings):
    application = create_app(settings)
    application.config["TESTING"] = True
    return application


@pytest.fixture()
def client(app):
    return app.test_client()


class FakePredictor:
    model_name = "ConvNeXt-Tiny-Recipe"
    model_version = "1.0.0"

    def predict(self, _image):
        probs = {
            "Calculus": 0.07,
            "Caries": 0.02,
            "Discoloration": 0.01,
            "Gingivitis": 0.86,
            "Hypodontia": 0.01,
            "Ulcer": 0.03,
        }
        return {
            "predicted_class": "Gingivitis",
            "class_probabilities": probs,
            "confidence": 0.86,
            "low_confidence": False,
            "confidence_threshold": 0.60,
            "model": self.model_name,
            "model_version": self.model_version,
            "disclaimer": "Screening aid only, not a diagnosis; consult a dentist.",
        }

    def generate_gradcam_overlay(self, _image):
        return "data:image/png;base64,AAAA"


@pytest.fixture()
def predictor(app):
    app.config["PREDICTOR"] = FakePredictor()
    app.config["MODEL_VERSION"] = "1.0.0"
    return app.config["PREDICTOR"]


def png_bytes(size: int = 128, color: tuple[int, int, int] = (180, 90, 90)) -> bytes:
    image = Image.new("RGB", (size, size), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def register(client, email="user@example.com", password="password123", name="Test User"):
    return client.post(
        "/api/auth/register",
        json={
            "name": name,
            "email": email,
            "password": password,
            "confirm_password": password,
        },
    )


def auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def seed_admin(app):
    now = utcnow()
    app.config["DB"].users.insert_one(
        {
            "name": "Admin",
            "email": "admin@example.com",
            "password_hash": hash_password("AdminPass123"),
            "role": "admin",
            "is_active": True,
            "created_at": now,
            "updated_at": now,
        }
    )
