"""JWT authentication and admin authorization decorators."""
from __future__ import annotations

from functools import wraps
from typing import Any, Callable

import jwt
from bson import ObjectId
from flask import current_app, g, request

from app.utils.responses import error


def _unauthorized(message: str, status: int = 401):
    return error(message, status)


def load_user_from_header() -> tuple[dict[str, Any] | None, Any]:
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None, _unauthorized("Authentication required.")
    token = header.split(" ", 1)[1].strip()
    if not token:
        return None, _unauthorized("Authentication required.")
    try:
        payload = jwt.decode(
            token,
            current_app.config["SETTINGS"].jwt_secret_key,
            algorithms=["HS256"],
        )
    except jwt.ExpiredSignatureError:
        return None, _unauthorized("Token has expired. Please log in again.")
    except jwt.InvalidTokenError:
        return None, _unauthorized("Invalid authentication token.")

    db = current_app.config["DB"]
    if db.revoked_tokens.find_one({"jti": payload.get("jti")}):
        return None, _unauthorized("This session has been logged out.")

    try:
        user = db.users.find_one({"_id": ObjectId(payload["sub"])})
    except Exception:
        return None, _unauthorized("Invalid authentication token.")
    if user is None:
        return None, _unauthorized("User account no longer exists.")
    if not user.get("is_active", True):
        return None, _unauthorized("This account is deactivated.", 403)
    g.current_user = user
    g.token_payload = payload
    return user, None


def jwt_required(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args, **kwargs):
        _user, failure = load_user_from_header()
        if failure is not None:
            return failure
        return fn(*args, **kwargs)

    return wrapper


def admin_required(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user, failure = load_user_from_header()
        if failure is not None:
            return failure
        if user.get("role") != "admin":
            return error("Admin access is required.", 403)
        return fn(*args, **kwargs)

    return wrapper
