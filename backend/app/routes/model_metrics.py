"""Model evaluation metrics read from MongoDB or results.json."""
from __future__ import annotations

from flask import Blueprint, current_app

from app.middleware.auth import jwt_required
from app.services.database import isoformat
from app.services.metrics_loader import load_results_file, protocol_summary
from app.utils.responses import ok

bp = Blueprint("model_metrics", __name__, url_prefix="/api/model")


def _public_metric(doc: dict) -> dict:
    payload = {k: v for k, v in doc.items() if k != "_id"}
    if "_id" in doc:
        payload["id"] = str(doc["_id"])
    if "evaluation_date" in payload:
        payload["evaluation_date"] = isoformat(payload["evaluation_date"]) or payload["evaluation_date"]
    return payload


@bp.get("/metrics")
@jwt_required
def metrics():
    settings = current_app.config["SETTINGS"]
    db = current_app.config["DB"]
    stored = [_public_metric(doc) for doc in db.model_metrics.find().sort("model_name", 1)]
    results = load_results_file(settings)
    source = "pending"
    if stored:
        source = "mongodb"
    elif results is not None:
        source = "results.json"
    return ok(
        {
            "available": bool(stored or results),
            "source": source,
            "metrics": stored,
            "results": results,
            "protocol": protocol_summary(settings),
            "message": None
            if stored or results
            else "Model metrics are not available yet. They are written by ai/evaluation/evaluate_all.py after training.",
        }
    )
