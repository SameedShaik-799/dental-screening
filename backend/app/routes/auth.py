"""Registration, login, logout, and current-user routes."""
from __future__ import annotations

from flask import Blueprint, current_app, g, request

from app.extensions import limiter
from app.middleware.auth import jwt_required
from app.services.database import public_user, utcnow
from app.services.security import hash_password, issue_token, revoke_token, verify_password
from app.utils.responses import error, ok
from app.utils.validators import validate_email

bp = Blueprint("auth", __name__, url_prefix="/api/auth")


@bp.post("/register")
@limiter.limit("8 per minute")
def register():
    body = request.get_json(silent=True) or {}
    name = str(body.get("name") or body.get("full_name") or "").strip()
    email = str(body.get("email") or "").strip().lower()
    password = str(body.get("password") or "")
    confirm = str(body.get("confirm_password") or body.get("confirmPassword") or "")
    if len(name) < 2:
        return error("Full name must be at least 2 characters.", 400)
    if not validate_email(email):
        return error("Enter a valid email address.", 400)
    if len(password) < 8:
        return error("Password must be at least 8 characters.", 400)
    if password != confirm:
        return error("Password and confirmation do not match.", 400)
    db = current_app.config["DB"]
    if db.users.find_one({"email": email}):
        return error("An account with this email already exists.", 409)
    now = utcnow()
    result = db.users.insert_one(
        {
            "name": name,
            "email": email,
            "password_hash": hash_password(password),
            "role": "user",
            "is_active": True,
            "created_at": now,
            "updated_at": now,
        }
    )
    user = db.users.find_one({"_id": result.inserted_id})
    token = issue_token(str(user["_id"]), user["role"])
    return ok({"token": token, "user": public_user(user)}, 201)


@bp.post("/login")
@limiter.limit("12 per minute")
def login():
    body = request.get_json(silent=True) or {}
    email = str(body.get("email") or "").strip().lower()
    password = str(body.get("password") or "")
    if not email or not password:
        return error("Email and password are required.", 400)
    user = current_app.config["DB"].users.find_one({"email": email})
    if user is None or not verify_password(password, user.get("password_hash", "")):
        return error("Invalid email or password.", 401)
    if not user.get("is_active", True):
        return error("This account is deactivated.", 403)
    token = issue_token(str(user["_id"]), user.get("role", "user"))
    return ok({"token": token, "user": public_user(user)})


@bp.post("/logout")
@jwt_required
def logout():
    revoke_token(g.token_payload)
    return ok({"message": "Logged out."})


@bp.get("/me")
@jwt_required
def me():
    return ok({"user": public_user(g.current_user)})
