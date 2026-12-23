"""Flask application factory."""
from __future__ import annotations

import sys
import os
from pathlib import Path

from flask import Flask, jsonify
from flask_cors import CORS
from flask_limiter.errors import RateLimitExceeded
from pymongo.errors import PyMongoError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.config.settings import Settings, load_settings, resolve_backend_path
from app.extensions import limiter
from app.services.image_storage import uses_vercel_blob

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or load_settings()
    app = Flask(__name__)
    app.config["SETTINGS"] = settings
    app.config["SECRET_KEY"] = settings.secret_key
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    storage = resolve_backend_path(settings.image_storage_dir)
    if not uses_vercel_blob():
        if os.environ.get("VERCEL") and os.name != "nt":
            storage = Path("/tmp/oral-screen-images")
        storage.mkdir(parents=True, exist_ok=True)
    app.config["IMAGE_STORAGE_DIR"] = str(storage)

    origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
    CORS(app, resources={r"/api/*": {"origins": origins or "*"}})

    limiter.enabled = settings.enable_rate_limit
    limiter.init_app(app)

    from app.services.database import connect_database

    try:
        app.config["DB"] = connect_database(settings)
    except Exception as exc:
        raise RuntimeError(f"Database connection failed: {exc}") from exc

    # Seed the configured administrator once in the selected database. This
    # works with both local mongomock and persistent MongoDB on serverless.
    if settings.flask_env != "testing":
        _seed_configured_admin(app.config["DB"], settings)

    app.config["PREDICTOR"] = None
    app.config["MODEL_VERSION"] = None
    if settings.require_model:
        artifacts = resolve_backend_path(settings.model_artifacts_dir)
        try:
            model_format = os.environ.get(
                "MODEL_FORMAT", "onnx" if os.environ.get("VERCEL") else "torch"
            ).strip().lower()
            if model_format == "onnx":
                from ai.inference.onnx_predictor import OnnxDentalScreeningPredictor

                predictor = OnnxDentalScreeningPredictor(
                    artifacts,
                    confidence_threshold=settings.confidence_threshold,
                )
            elif model_format == "torch":
                from ai.inference.predictor import DentalScreeningPredictor

                predictor = DentalScreeningPredictor(
                    artifacts,
                    confidence_threshold=settings.confidence_threshold,
                )
            else:
                raise ValueError("MODEL_FORMAT must be 'onnx' or 'torch'.")
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Model artifacts are missing. {exc} "
                "Create the deployed ONNX artifact with ai.inference.export_onnx, "
                "or set REQUIRE_MODEL=false to boot without inference."
            ) from exc
        app.config["PREDICTOR"] = predictor
        app.config["MODEL_VERSION"] = predictor.model_version

    from app.routes.admin import bp as admin_bp
    from app.routes.auth import bp as auth_bp
    from app.routes.model_metrics import bp as metrics_bp
    from app.routes.predict import bp as predict_bp
    from app.routes.profile import bp as profile_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(profile_bp)
    app.register_blueprint(metrics_bp)
    app.register_blueprint(admin_bp)

    @app.get("/api/health")
    def health():
        db_ok = True
        try:
            app.config["DB"].command("ping")
        except Exception:
            db_ok = settings.use_mongomock
        return jsonify(
            {
                "success": True,
                "database": db_ok,
                "model_loaded": app.config.get("PREDICTOR") is not None,
                "model_version": app.config.get("MODEL_VERSION"),
            }
        )

    @app.errorhandler(RateLimitExceeded)
    def rate_limited(_exc: RateLimitExceeded):
        return jsonify({"success": False, "error": "Too many requests. Please wait and try again."}), 429

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_exc: RequestEntityTooLarge):
        return jsonify(
            {
                "success": False,
                "error": f"File exceeds the {settings.max_upload_mb} MB upload limit.",
            }
        ), 413

    @app.errorhandler(PyMongoError)
    def db_error(exc: PyMongoError):
        app.logger.exception("Database error: %s", exc)
        return jsonify({"success": False, "error": "The database request failed."}), 503

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        return jsonify({"success": False, "error": exc.description}), exc.code

    @app.errorhandler(Exception)
    def unexpected(exc: Exception):
        app.logger.exception("Unhandled error: %s", exc)
        return jsonify({"success": False, "error": "An unexpected server error occurred."}), 500

    return app


def _seed_configured_admin(db, settings: Settings) -> None:
    email = settings.admin_email.strip().lower()
    password = settings.admin_password
    if not email and not password:
        return
    from app.services.security import hash_password
    from app.services.database import utcnow
    from app.utils.validators import validate_email

    if not validate_email(email) or len(password) < 8:
        raise RuntimeError(
            "Demo mode requires a valid ADMIN_EMAIL and an ADMIN_PASSWORD of at least 8 characters."
        )
    existing = db.users.find_one({"email": email})
    if existing is not None and existing.get("role") == "admin":
        return
    now = utcnow()
    fields = {
        "name": settings.admin_name or "System Administrator",
        "email": email,
        "password_hash": hash_password(password),
        "role": "admin",
        "is_active": True,
        "updated_at": now,
    }
    if existing is None:
        fields["created_at"] = now
        db.users.insert_one(fields)
    else:
        db.users.update_one({"_id": existing["_id"]}, {"$set": fields})
