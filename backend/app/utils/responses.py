"""Consistent JSON API responses."""
from __future__ import annotations

from typing import Any

from flask import jsonify


def error(message: str, status: int):
    return jsonify({"success": False, "error": message}), status


def ok(payload: dict[str, Any] | None = None, status: int = 200):
    body: dict[str, Any] = {"success": True}
    if payload:
        body.update(payload)
    return jsonify(body), status
