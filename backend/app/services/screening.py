"""Dashboard aggregations and image-file cleanup."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bson import ObjectId

from app.services.database import screening_for_owner


def delete_image_file(storage_dir: Path, image_ref: str | None) -> None:
    if not image_ref:
        return
    path = (storage_dir / image_ref).resolve()
    if storage_dir.resolve() not in path.parents:
        return
    if path.exists() and path.is_file():
        path.unlink()


def user_dashboard(screenings: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(screenings)
    class_counts: Counter[str] = Counter()
    confidence_sum = 0.0
    histogram = [
        {"bucket": "0.0–0.4", "count": 0},
        {"bucket": "0.4–0.6", "count": 0},
        {"bucket": "0.6–0.8", "count": 0},
        {"bucket": "0.8–1.0", "count": 0},
    ]
    by_day: dict[str, int] = {}
    for doc in screenings:
        label = str(doc.get("predicted_class") or "Unknown")
        class_counts[label] += 1
        confidence = float(doc.get("confidence") or 0.0)
        confidence_sum += confidence
        if confidence < 0.4:
            histogram[0]["count"] += 1
        elif confidence < 0.6:
            histogram[1]["count"] += 1
        elif confidence < 0.8:
            histogram[2]["count"] += 1
        else:
            histogram[3]["count"] += 1
        created = doc.get("created_at")
        if isinstance(created, datetime):
            key = created.date().isoformat()
            by_day[key] = by_day.get(key, 0) + 1
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    recent = sorted(screenings, key=lambda d: d.get("created_at") or epoch, reverse=True)[:6]

    return {
        "total_screenings": total,
        "average_confidence": round(confidence_sum / total, 6) if total else 0.0,
        "class_counts": [{"class_name": name, "count": count} for name, count in sorted(class_counts.items())],
        "confidence_histogram": histogram,
        "screenings_over_time": [
            {"date": day, "count": count} for day, count in sorted(by_day.items())
        ],
        "recent_screenings": [screening_for_owner(doc) for doc in recent],
    }


def owned_screening(db, user_id: ObjectId, screening_id: ObjectId):
    return db.screenings.find_one({"_id": screening_id, "user_id": user_id})
