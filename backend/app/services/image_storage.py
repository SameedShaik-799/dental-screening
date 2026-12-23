"""Private image storage for local development and Vercel deployments."""
from __future__ import annotations

import os
from pathlib import Path


def uses_vercel_blob() -> bool:
    return bool(os.environ.get("BLOB_READ_WRITE_TOKEN"))


def save_image(storage_dir: Path, image_ref: str, content: bytes) -> str:
    if uses_vercel_blob():
        from vercel.blob import sync as blob

        result = blob.put_blob(
            f"screenings/{image_ref}",
            content,
            access="private",
            content_type="image/jpeg",
        )
        return result.pathname

    storage_dir.mkdir(parents=True, exist_ok=True)
    (storage_dir / image_ref).write_bytes(content)
    return image_ref


def read_image(storage_dir: Path, image_ref: str) -> bytes | None:
    if uses_vercel_blob():
        from vercel.blob import sync as blob

        try:
            return blob.get_blob(image_ref, access="private").body
        except FileNotFoundError:
            return None

    path = (storage_dir / image_ref).resolve()
    if storage_dir.resolve() not in path.parents or not path.is_file():
        return None
    return path.read_bytes()


def delete_image(storage_dir: Path, image_ref: str | None) -> None:
    if not image_ref:
        return
    if uses_vercel_blob():
        from vercel.blob import sync as blob

        blob.delete_blob(image_ref)
        return

    path = (storage_dir / image_ref).resolve()
    if storage_dir.resolve() not in path.parents:
        return
    if path.is_file():
        path.unlink()
