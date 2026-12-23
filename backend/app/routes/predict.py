"""Image upload, inference, history, and optional Grad-CAM."""
from __future__ import annotations

import threading
import uuid
from io import BytesIO
from pathlib import Path

from flask import Blueprint, Response, current_app, g, request
from werkzeug.utils import secure_filename

from app.extensions import limiter
from app.middleware.auth import jwt_required
from app.services.database import parse_object_id, screening_for_owner, utcnow
from app.services.image_storage import read_image, save_image
from app.services.screening import delete_image_file, owned_screening, user_dashboard
from app.utils.responses import error, ok
from app.utils.validators import validate_and_strip_image

bp = Blueprint("predict", __name__, url_prefix="/api")
_infer_lock = threading.Lock()


def _storage_dir() -> Path:
    return Path(current_app.config["IMAGE_STORAGE_DIR"])


def _predictor():
    predictor = current_app.config.get("PREDICTOR")
    if predictor is None:
        return None
    return predictor


@bp.get("/dashboard")
@jwt_required
def dashboard():
    docs = list(current_app.config["DB"].screenings.find({"user_id": g.current_user["_id"]}))
    return ok(user_dashboard(docs))


@bp.post("/predict")
@jwt_required
@limiter.limit("20 per minute")
def predict():
    predictor = _predictor()
    if predictor is None:
        return error(
            "The screening model is not loaded. Train the ConvNeXt recipe and export artifacts, then restart the API.",
            503,
        )
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return error("Missing image file. Send multipart form field 'image'.", 400)
    raw = upload.read()
    settings = current_app.config["SETTINGS"]
    try:
        image, stripped, width, height, _mime = validate_and_strip_image(
            raw,
            max_bytes=settings.max_upload_mb * 1024 * 1024,
        )
    except ValueError as exc:
        return error(str(exc), 400)

    include_gradcam = request.args.get("gradcam", "").lower() in {"1", "true", "yes"}
    if include_gradcam and not getattr(predictor, "supports_gradcam", True):
        return error("Grad-CAM is unavailable in this lightweight model deployment.", 501)
    try:
        with _infer_lock:
            result = predictor.predict(image)
            gradcam = None
            if include_gradcam:
                gradcam = predictor.generate_gradcam_overlay(image)
    except Exception:
        current_app.logger.exception("Inference failed")
        return error("The model could not classify this image.", 500)

    image_name = f"{uuid.uuid4().hex}.jpg"
    image_ref = save_image(_storage_dir(), image_name, stripped)
    doc = {
        "user_id": g.current_user["_id"],
        "image_ref": image_ref,
        "original_filename": secure_filename(upload.filename)[:180],
        "image_width": width,
        "image_height": height,
        "predicted_class": result["predicted_class"],
        "class_probabilities": result["class_probabilities"],
        "confidence": result["confidence"],
        "low_confidence": result["low_confidence"],
        "model": result["model"],
        "model_version": result["model_version"],
        "disclaimer": result["disclaimer"],
        "created_at": utcnow(),
    }
    inserted = current_app.config["DB"].screenings.insert_one(doc)
    doc["_id"] = inserted.inserted_id
    payload = screening_for_owner(doc)
    payload.update(
        {
            "prediction_id": payload["id"],
            "predicted_class": result["predicted_class"],
            "class_probabilities": result["class_probabilities"],
            "confidence": result["confidence"],
            "low_confidence": result["low_confidence"],
            "confidence_threshold": result["confidence_threshold"],
            "model": result["model"],
            "model_version": result["model_version"],
            "disclaimer": result["disclaimer"],
        }
    )
    if gradcam:
        payload["gradcam"] = gradcam
        payload["gradcam_note"] = (
            "Attention aid only. Grad-CAM was not validated against lesion regions."
        )
    return ok(payload, 201)


@bp.get("/predictions")
@jwt_required
def list_predictions():
    cursor = (
        current_app.config["DB"]
        .screenings.find({"user_id": g.current_user["_id"]})
        .sort("created_at", -1)
    )
    return ok({"predictions": [screening_for_owner(doc) for doc in cursor]})


@bp.get("/predictions/<screening_id>")
@jwt_required
def get_prediction(screening_id: str):
    oid = parse_object_id(screening_id)
    if oid is None:
        return error("Screening not found.", 404)
    doc = owned_screening(current_app.config["DB"], g.current_user["_id"], oid)
    if doc is None:
        return error("Screening not found.", 404)
    return ok({"prediction": screening_for_owner(doc)})


@bp.get("/predictions/<screening_id>/image")
@jwt_required
def get_image(screening_id: str):
    oid = parse_object_id(screening_id)
    if oid is None:
        return error("Screening not found.", 404)
    doc = owned_screening(current_app.config["DB"], g.current_user["_id"], oid)
    if doc is None:
        return error("Screening not found.", 404)
    image_bytes = read_image(_storage_dir(), doc["image_ref"])
    if image_bytes is None:
        return error("Stored image is missing.", 404)
    return Response(image_bytes, mimetype="image/jpeg")


@bp.delete("/predictions/<screening_id>")
@jwt_required
def delete_prediction(screening_id: str):
    oid = parse_object_id(screening_id)
    if oid is None:
        return error("Screening not found.", 404)
    db = current_app.config["DB"]
    doc = owned_screening(db, g.current_user["_id"], oid)
    if doc is None:
        return error("Screening not found.", 404)
    delete_image_file(_storage_dir(), doc.get("image_ref"))
    db.screenings.delete_one({"_id": oid, "user_id": g.current_user["_id"]})
    return ok({"message": "Screening and image deleted."})


@bp.post("/predictions/<screening_id>/gradcam")
@jwt_required
@limiter.limit("20 per minute")
def gradcam(screening_id: str):
    predictor = _predictor()
    if predictor is None:
        return error("The screening model is not loaded.", 503)
    if not getattr(predictor, "supports_gradcam", True):
        return error("Grad-CAM is unavailable in this lightweight model deployment.", 501)
    oid = parse_object_id(screening_id)
    if oid is None:
        return error("Screening not found.", 404)
    doc = owned_screening(current_app.config["DB"], g.current_user["_id"], oid)
    if doc is None:
        return error("Screening not found.", 404)
    image_bytes = read_image(_storage_dir(), doc["image_ref"])
    if image_bytes is None:
        return error("Stored image is missing.", 404)
    from PIL import Image

    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        try:
            with _infer_lock:
                overlay = predictor.generate_gradcam_overlay(rgb)
        except Exception:
            current_app.logger.exception("Grad-CAM failed")
            return error("Attention map could not be generated for this image.", 500)
    return ok(
        {
            "gradcam": overlay,
            "gradcam_note": "Attention aid only. Grad-CAM was not validated against lesion regions.",
        }
    )
