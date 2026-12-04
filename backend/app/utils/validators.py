"""Input validation, image magic-byte content checking, and EXIF stripping."""
from __future__ import annotations

import io
import re
from typing import Tuple

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def validate_email(email: str) -> bool:
    return bool(EMAIL_REGEX.match(email.strip()))


def validate_and_strip_image(
    raw_bytes: bytes,
    max_bytes: int = 5 * 1024 * 1024,
    min_side: int = 64,
) -> Tuple[Image.Image, bytes, int, int, str]:
    """
    Validate uploaded file strictly by content (not filename extension),
    check minimum dimensions (>= 64 px side), apply EXIF orientation safely,
    and re-encode as RGB JPEG/PNG/WebP with ALL EXIF metadata stripped.
    Returns (pil_image, stripped_bytes, width, height, mime_type).
    """
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img2:
            fmt = (img2.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                raise ValueError(f"Unsupported image format '{fmt}'. Allowed: JPG, PNG, WebP.")
            # Apply EXIF orientation tag before stripping metadata
            oriented = ImageOps.exif_transpose(img2)
            width, height = oriented.size
            if width < min_side or height < min_side:
                raise ValueError(f"Image dimensions ({width}x{height}) are too small; minimum side is {min_side} px.")
            rgb = oriented.convert("RGB")
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Corrupt or invalid image file: {exc}") from exc

    # Re-encode cleanly without EXIF or ancillary metadata chunks
    out_buf = io.BytesIO()
    rgb.save(out_buf, format="JPEG", quality=92)
    stripped_bytes = out_buf.getvalue()
    return rgb, stripped_bytes, width, height, "image/jpeg"
