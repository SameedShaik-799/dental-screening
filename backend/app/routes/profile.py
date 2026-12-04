"""Profile view, update, and password change."""
from __future__ import annotations

from flask import Blueprint, current_app, g, request

from app.middleware.auth import jwt_required
from app.services.database import public_user, utcnow
from app.services.security import hash_password, verify_password
from app.utils.responses import error, ok
from app.utils.validators import validate_email

bp = Blueprint("profile", __name__, url_prefix="/api/profile")


@bp.get("")
@jwt_required
def get_profile():
    return ok({"profile": public_user(g.current_user)})


@bp.put("")
@jwt_required
def update_profile():
    body = request.get_json(silent=True) or {}
    updates: dict = {"updated_at": utcnow()}
    if "name" in body or "full_name" in body:
        name = str(body.get("name") or body.get("full_name") or "").strip()
        if len(name) < 2:
            return error("Full name must be at least 2 characters.", 400)
        updates["name"] = name
    if "email" in body:
        email = str(body.get("email") or "").strip().lower()
        if not validate_email(email):
            return error("Enter a valid email address.", 400)
        existing = current_app.config["DB"].users.find_one({"email": email})
        if existing is not None and existing["_id"] != g.current_user["_id"]:
            return error("An account with this email already exists.", 409)
        updates["email"] = email

    password = body.get("new_password") or body.get("password")
    if password:
        current_password = str(body.get("current_password") or "")
        confirm = str(body.get("confirm_password") or body.get("confirmPassword") or password)
        if not verify_password(current_password, g.current_user.get("password_hash", "")):
            return error("Current password is incorrect.", 400)
        if len(str(password)) < 8:
            return error("New password must be at least 8 characters.", 400)
        if str(password) != confirm:
            return error("New password and confirmation do not match.", 400)
        updates["password_hash"] = hash_password(str(password))

    if len(updates) == 1:
        return error("No profile changes were provided.", 400)
    db = current_app.config["DB"]
    db.users.update_one({"_id": g.current_user["_id"]}, {"$set": updates})
    user = db.users.find_one({"_id": g.current_user["_id"]})
    return ok({"profile": public_user(user)})
