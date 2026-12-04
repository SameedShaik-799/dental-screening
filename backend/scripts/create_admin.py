"""Create or update the first administrator from ADMIN_EMAIL and ADMIN_PASSWORD."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent
sys.path.insert(0, str(BACKEND_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from app.config.settings import load_settings  # noqa: E402
from app.services.database import connect_database, utcnow  # noqa: E402
from app.services.security import hash_password  # noqa: E402
from app.utils.validators import validate_email  # noqa: E402


def main() -> None:
    settings = load_settings()
    if not settings.admin_email or not settings.admin_password:
        raise SystemExit("Set ADMIN_EMAIL and ADMIN_PASSWORD in the environment or .env.")
    if not validate_email(settings.admin_email):
        raise SystemExit("ADMIN_EMAIL is not a valid email address.")
    if len(settings.admin_password) < 8:
        raise SystemExit("ADMIN_PASSWORD must be at least 8 characters.")

    db = connect_database(settings)
    email = settings.admin_email.strip().lower()
    now = utcnow()
    existing = db.users.find_one({"email": email})
    fields = {
        "name": settings.admin_name or "System Administrator",
        "email": email,
        "password_hash": hash_password(settings.admin_password),
        "role": "admin",
        "is_active": True,
        "updated_at": now,
    }
    if existing is None:
        fields["created_at"] = now
        db.users.insert_one(fields)
        print(f"Created admin account for {email}.")
    else:
        db.users.update_one({"_id": existing["_id"]}, {"$set": fields})
        print(f"Updated existing account {email} to admin.")


if __name__ == "__main__":
    main()
