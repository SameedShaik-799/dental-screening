"""MongoDB (or mongomock) connection, indexes, and document helpers."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import ASCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.config.settings import Settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def connect_database(settings: Settings) -> Database:
    if settings.use_mongomock:
        import mongomock

        client = mongomock.MongoClient()
    else:
        if not settings.mongodb_uri:
            raise RuntimeError(
                "MONGODB_URI is not set. Add it to .env, or set USE_MONGOMOCK=true for local tests."
            )
        client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
        client.admin.command("ping")
    db = client[settings.mongodb_db_name]
    ensure_indexes(db)
    return db


def ensure_indexes(db: Database) -> None:
    db.users.create_index("email", unique=True)
    db.screenings.create_index([("user_id", ASCENDING), ("created_at", ASCENDING)])
    db.revoked_tokens.create_index("jti", unique=True)
    db.revoked_tokens.create_index("exp")


def parse_object_id(value: str) -> ObjectId | None:
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        return None


def isoformat(value: Any) -> str | None:
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return None


def public_user(user: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(user["_id"]),
        "name": user.get("name", ""),
        "email": user.get("email", ""),
        "role": user.get("role", "user"),
        "is_active": bool(user.get("is_active", True)),
        "created_at": isoformat(user.get("created_at")),
        "updated_at": isoformat(user.get("updated_at")),
    }


def screening_for_owner(doc: dict[str, Any]) -> dict[str, Any]:
    screening_id = str(doc["_id"])
    return {
        "id": screening_id,
        "predicted_class": doc.get("predicted_class"),
        "class_probabilities": doc.get("class_probabilities", {}),
        "confidence": doc.get("confidence"),
        "low_confidence": bool(doc.get("low_confidence", False)),
        "model_version": doc.get("model_version"),
        "model": doc.get("model"),
        "image_width": doc.get("image_width"),
        "image_height": doc.get("image_height"),
        "created_at": isoformat(doc.get("created_at")),
        "disclaimer": doc.get("disclaimer"),
        "image_url": f"/api/predictions/{screening_id}/image",
    }


def screening_for_admin(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(doc["_id"]),
        "user_id": str(doc.get("user_id")),
        "predicted_class": doc.get("predicted_class"),
        "confidence": doc.get("confidence"),
        "low_confidence": bool(doc.get("low_confidence", False)),
        "model_version": doc.get("model_version"),
        "image_width": doc.get("image_width"),
        "image_height": doc.get("image_height"),
        "created_at": isoformat(doc.get("created_at")),
    }


def is_db_error(exc: Exception) -> bool:
    return isinstance(exc, PyMongoError)
