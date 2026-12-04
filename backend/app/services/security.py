"""Password hashing and JWT issue / revoke helpers."""
from __future__ import annotations

import uuid
from datetime import timedelta
from typing import Any

import bcrypt
import jwt
from flask import current_app

from app.services.database import utcnow


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        return False


def issue_token(user_id: str, role: str) -> str:
    settings = current_app.config["SETTINGS"]
    now = utcnow()
    payload = {
        "sub": user_id,
        "role": role,
        "jti": uuid.uuid4().hex,
        "iat": int(now.timestamp()),
        "exp": now + timedelta(hours=settings.jwt_expires_hours),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm="HS256")


def decode_token(token: str) -> dict[str, Any]:
    settings = current_app.config["SETTINGS"]
    return jwt.decode(token, settings.jwt_secret_key, algorithms=["HS256"])


def revoke_token(payload: dict[str, Any]) -> None:
    exp = payload.get("exp")
    current_app.config["DB"].revoked_tokens.update_one(
        {"jti": payload["jti"]},
        {"$setOnInsert": {"jti": payload["jti"], "exp": exp, "revoked_at": utcnow()}},
        upsert=True,
    )
