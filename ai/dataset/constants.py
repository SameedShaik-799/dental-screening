"""Shared dataset constants and canonical label mapping."""
from __future__ import annotations

import json
from pathlib import Path

CANONICAL_CLASSES: list[str] = [
    "Calculus",
    "Caries",
    "Discoloration",
    "Gingivitis",
    "Hypodontia",
    "Ulcer",
]

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CANONICAL_CLASSES)}


def load_label_map(path: Path) -> dict[int, str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in raw.items()}
