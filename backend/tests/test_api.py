"""Functional checks for auth, prediction, privacy, and admin access."""
from __future__ import annotations

import io
from dataclasses import replace

from PIL import Image

from app import create_app
from tests.conftest import auth_header, png_bytes, register, seed_admin


def test_register_login_and_reject_bad_credentials(client):
    created = register(client)
    assert created.status_code == 201
    body = created.get_json()
    assert body["user"]["role"] == "user"
    assert "password_hash" not in body["user"]
    assert "password" not in body["user"]

    duplicate = register(client)
    assert duplicate.status_code == 409

    bad = client.post("/api/auth/login", json={"email": "user@example.com", "password": "wrong-pass"})
    assert bad.status_code == 401

    good = client.post("/api/auth/login", json={"email": "user@example.com", "password": "password123"})
    assert good.status_code == 200
    assert good.get_json()["token"]


def test_protected_routes_require_auth(client):
    assert client.get("/api/dashboard").status_code == 401
    assert client.post("/api/predict").status_code == 401
    assert client.get("/api/admin/users").status_code == 401


def test_upload_validation_and_prediction_roundtrip(client, predictor):
    token = register(client).get_json()["token"]
    headers = auth_header(token)

    missing = client.post("/api/predict", headers=headers, data={})
    assert missing.status_code == 400

    text = client.post(
        "/api/predict",
        headers=headers,
        data={"image": (io.BytesIO(b"not-an-image"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert text.status_code == 400

    tiny = client.post(
        "/api/predict",
        headers=headers,
        data={"image": (io.BytesIO(png_bytes(20)), "tiny.png")},
        content_type="multipart/form-data",
    )
    assert tiny.status_code == 400

    ok = client.post(
        "/api/predict",
        headers=headers,
        data={"image": (io.BytesIO(png_bytes(128)), "tooth.png")},
        content_type="multipart/form-data",
    )
    assert ok.status_code == 201
    payload = ok.get_json()
    assert payload["predicted_class"] == "Gingivitis"
    assert set(payload["class_probabilities"]) == {
        "Calculus",
        "Caries",
        "Discoloration",
        "Gingivitis",
        "Hypodontia",
        "Ulcer",
    }
    assert "diagnosis" in payload["disclaimer"].lower() or "not a diagnosis" in payload["disclaimer"].lower()
    prediction_id = payload["prediction_id"]

    history = client.get("/api/predictions", headers=headers)
    assert history.status_code == 200
    assert len(history.get_json()["predictions"]) == 1

    image = client.get(f"/api/predictions/{prediction_id}/image", headers=headers)
    assert image.status_code == 200
    assert image.mimetype == "image/jpeg"
    with Image.open(io.BytesIO(image.data)) as stored:
        assert stored.getexif() == {}

    dashboard = client.get("/api/dashboard", headers=headers)
    assert dashboard.get_json()["total_screenings"] == 1

    deleted = client.delete(f"/api/predictions/{prediction_id}", headers=headers)
    assert deleted.status_code == 200
    assert client.get(f"/api/predictions/{prediction_id}", headers=headers).status_code == 404


def test_users_cannot_read_each_others_screenings(client, predictor):
    token_a = register(client, email="a@example.com").get_json()["token"]
    token_b = register(client, email="b@example.com", name="Other User").get_json()["token"]
    created = client.post(
        "/api/predict",
        headers=auth_header(token_a),
        data={"image": (io.BytesIO(png_bytes()), "a.png")},
        content_type="multipart/form-data",
    )
    prediction_id = created.get_json()["prediction_id"]
    assert client.get(f"/api/predictions/{prediction_id}", headers=auth_header(token_b)).status_code == 404
    assert client.get(f"/api/predictions/{prediction_id}/image", headers=auth_header(token_b)).status_code == 404
    assert client.delete(f"/api/predictions/{prediction_id}", headers=auth_header(token_b)).status_code == 404


def test_admin_routes_are_forbidden_for_users_and_hide_secrets(client, app):
    seed_admin(app)
    user_token = register(client).get_json()["token"]
    assert client.get("/api/admin/users", headers=auth_header(user_token)).status_code == 403
    assert client.get("/api/admin/stats", headers=auth_header(user_token)).status_code == 403
    assert client.get("/api/admin/predictions", headers=auth_header(user_token)).status_code == 403

    admin_token = client.post(
        "/api/auth/login",
        json={"email": "admin@example.com", "password": "AdminPass123"},
    ).get_json()["token"]
    users = client.get("/api/admin/users", headers=auth_header(admin_token))
    assert users.status_code == 200
    raw = users.get_data(as_text=True)
    assert "password_hash" not in raw
    listed = users.get_json()["users"]
    target = next(user for user in listed if user["email"] == "user@example.com")
    deactivated = client.put(
        f"/api/admin/users/{target['id']}",
        headers=auth_header(admin_token),
        json={"is_active": False},
    )
    assert deactivated.status_code == 200
    blocked = client.post(
        "/api/auth/login",
        json={"email": "user@example.com", "password": "password123"},
    )
    assert blocked.status_code == 403


def test_model_metrics_do_not_invent_scores_when_results_missing(client, tmp_path, monkeypatch):
    token = register(client).get_json()["token"]
    response = client.get("/api/model/metrics", headers=auth_header(token))
    body = response.get_json()
    assert response.status_code == 200
    assert body["protocol"]["raw_images"] == 12320
    assert body["protocol"]["total_groups"] == 2537
    # Training has not produced results.json yet, so model scores stay empty.
    if body["results"] is None:
        assert body["available"] is False
        assert body["metrics"] == []


def test_logout_revokes_token(client):
    token = register(client).get_json()["token"]
    assert client.post("/api/auth/logout", headers=auth_header(token)).status_code == 200
    assert client.get("/api/auth/me", headers=auth_header(token)).status_code == 401


def test_profile_update_and_password_change(client):
    token = register(client).get_json()["token"]
    headers = auth_header(token)
    updated = client.put("/api/profile", headers=headers, json={"name": "New Name"})
    assert updated.status_code == 200
    assert updated.get_json()["profile"]["name"] == "New Name"
    changed = client.put(
        "/api/profile",
        headers=headers,
        json={
            "current_password": "password123",
            "new_password": "newpassword1",
            "confirm_password": "newpassword1",
        },
    )
    assert changed.status_code == 200
    relogin = client.post(
        "/api/auth/login",
        json={"email": "user@example.com", "password": "newpassword1"},
    )
    assert relogin.status_code == 200


def test_no_atlas_demo_mode_seeds_admin(tmp_path, settings):
    demo_settings = replace(
        settings,
        flask_env="development",
        admin_email="demo-admin@example.com",
        admin_password="demo-password-123",
        image_storage_dir=str(tmp_path / "demo-images"),
    )
    demo_app = create_app(demo_settings)
    response = demo_app.test_client().post(
        "/api/auth/login",
        json={"email": "demo-admin@example.com", "password": "demo-password-123"},
    )
    assert response.status_code == 200
    assert response.get_json()["user"]["role"] == "admin"
