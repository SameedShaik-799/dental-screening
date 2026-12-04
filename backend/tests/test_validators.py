"""Upload validation and label-map checks."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from app.utils.validators import validate_and_strip_image, validate_email

ROOT = Path(__file__).resolve().parents[2]


def _png(size: int) -> bytes:
    image = Image.new("RGB", (size, size), (10, 20, 30))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_email_format():
    assert validate_email("student@college.edu")
    assert not validate_email("not-an-email")
    assert not validate_email("missing@domain")


def test_rejects_empty_non_image_and_tiny():
    with pytest.raises(ValueError, match="empty"):
        validate_and_strip_image(b"")
    with pytest.raises(ValueError, match="Corrupt|invalid"):
        validate_and_strip_image(b"this is not an image payload")
    with pytest.raises(ValueError, match="too small"):
        validate_and_strip_image(_png(32))


def test_accepts_png_strips_to_jpeg_without_exif():
    image, stripped, width, height, mime = validate_and_strip_image(_png(96))
    assert (width, height) == (96, 96)
    assert mime == "image/jpeg"
    assert stripped[:2] == b"\xff\xd8"
    assert image.getexif() == {}


def test_label_map_matches_canonical_order():
    label_map = json.loads((ROOT / "ai" / "dataset" / "label_map.json").read_text(encoding="utf-8"))
    expected = {
        "0": "Calculus",
        "1": "Caries",
        "2": "Discoloration",
        "3": "Gingivitis",
        "4": "Hypodontia",
        "5": "Ulcer",
    }
    assert label_map == expected
