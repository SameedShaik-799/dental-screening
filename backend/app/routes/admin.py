"""Administrator user management and aggregate activity."""
from __future__ import annotations

from flask import Blueprint, current_app, g, request

from app.middleware.auth import admin_required
from app.services.database import parse_object_id, public_user, screening_for_admin, utcnow
from app.services.screening import delete_image_file
from app.utils.responses import error, ok

bp = Blueprint("admin", __name__, url_prefix="/api/admin")


def _storage():
    from pathlib import Path

    return Path(current_app.config["IMAGE_STORAGE_DIR"])


@bp.get("/users")
@admin_required
def list_users():
    users = []
    for doc in current_app.config["DB"].users.find().sort("created_at", -1):
        public = public_user(doc)
        public["screening_count"] = current_app.config["DB"].screenings.count_documents(
            {"user_id": doc["_id"]}
        )
        users.append(public)
    return ok({"users": users})


@bp.put("/users/<user_id>")
@admin_required
def update_user(user_id: str):
    oid = parse_object_id(user_id)
    if oid is None:
        return error("User not found.", 404)
    if oid == g.current_user["_id"]:
        return error("You cannot change your own active status here.", 400)
    body = request.get_json(silent=True) or {}
    if "is_active" not in body:
        return error("Provide is_active as true or false.", 400)
    is_active = bool(body.get("is_active"))
    db = current_app.config["DB"]
    result = db.users.update_one(
        {"_id": oid},
        {"$set": {"is_active": is_active, "updated_at": utcnow()}},
    )
    if result.matched_count == 0:
        return error("User not found.", 404)
    user = db.users.find_one({"_id": oid})
    return ok({"user": public_user(user)})


@bp.delete("/users/<user_id>")
@admin_required
def delete_user(user_id: str):
    oid = parse_object_id(user_id)
    if oid is None:
        return error("User not found.", 404)
    if oid == g.current_user["_id"]:
        return error("You cannot delete your own admin account.", 400)
    db = current_app.config["DB"]
    user = db.users.find_one({"_id": oid})
    if user is None:
        return error("User not found.", 404)
    storage = _storage()
    for screening in db.screenings.find({"user_id": oid}):
        delete_image_file(storage, screening.get("image_ref"))
    db.screenings.delete_many({"user_id": oid})
    db.users.delete_one({"_id": oid})
    return ok({"message": "User and their screenings were deleted."})


@bp.get("/stats")
@admin_required
def stats():
    db = current_app.config["DB"]
    class_counts: dict[str, int] = {}
    for doc in db.screenings.aggregate(
        [{"$group": {"_id": "$predicted_class", "count": {"$sum": 1}}}]
    ):
        class_counts[str(doc["_id"])] = int(doc["count"])
    return ok(
        {
            "users": db.users.count_documents({}),
            "active_users": db.users.count_documents({"is_active": True}),
            "total_screenings": db.screenings.count_documents({}),
            "class_counts": class_counts,
            "model_loaded": current_app.config.get("PREDICTOR") is not None,
            "model_version": current_app.config.get("MODEL_VERSION"),
        }
    )


@bp.get("/predictions")
@admin_required
def activity():
    docs = (
        current_app.config["DB"].screenings.find(
            {},
            {
                "image_ref": 0,
                "class_probabilities": 0,
                "original_filename": 0,
            },
        )
        .sort("created_at", -1)
        .limit(200)
    )
    return ok({"predictions": [screening_for_admin(doc) for doc in docs]})
