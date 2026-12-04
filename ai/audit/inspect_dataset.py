"""Inspect the raw Oral Diseases dataset directory without assuming folder names or counts."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def inspect_dataset(dataset_dir: Path, output_json: Path | None = None) -> dict[str, Any]:
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    folder_stats: dict[str, dict[str, Any]] = {}
    top_entries = sorted([p for p in dataset_dir.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    root_files = [p for p in dataset_dir.iterdir() if p.is_file()]

    ext_counts: Counter[str] = Counter()
    corrupt_files: list[str] = []
    mode_counts: Counter[str] = Counter()
    resolution_samples: dict[str, Counter[tuple[int, int]]] = defaultdict(Counter)

    for top_dir in top_entries:
        sub_tree_counts: dict[str, int] = {}
        total_images = 0
        total_other = 0
        for dirpath, _, filenames in os.walk(top_dir):
            rel_sub = str(Path(dirpath).relative_to(dataset_dir))
            img_in_dir = 0
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                ext = fpath.suffix.lower()
                ext_counts[ext] += 1
                if ext not in IMAGE_EXTENSIONS:
                    total_other += 1
                    continue
                img_in_dir += 1
                total_images += 1
                try:
                    with Image.open(fpath) as img:
                        mode_counts[img.mode] += 1
                        resolution_samples[top_dir.name][img.size] += 1
                except (UnidentifiedImageError, OSError, ValueError):
                    corrupt_files.append(str(fpath))
            if img_in_dir > 0 or len(filenames) > 0:
                sub_tree_counts[rel_sub] = img_in_dir

        folder_stats[top_dir.name] = {
            "total_images": total_images,
            "non_image_files": total_other,
            "subfolders": sub_tree_counts,
            "top_resolutions": [
                {"width": w, "height": h, "count": c}
                for (w, h), c in resolution_samples[top_dir.name].most_common(10)
            ],
        }

    report = {
        "dataset_dir": str(dataset_dir.resolve()),
        "top_level_directories": [p.name for p in top_entries],
        "root_files_count": len(root_files),
        "extension_counts": dict(ext_counts),
        "image_mode_counts": dict(mode_counts),
        "corrupt_files_count": len(corrupt_files),
        "corrupt_files": corrupt_files[:50],
        "folders": folder_stats,
    }

    print(json.dumps(report, indent=2))
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect raw Oral Diseases dataset directory.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(os.environ.get("DATASET_DIR", "ai/dataset/raw")),
        help="Path to raw dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ai/evaluation/raw_inspection.json"),
        help="Optional path to save inspection JSON.",
    )
    args = parser.parse_args()
    inspect_dataset(args.dataset_dir, args.output)


if __name__ == "__main__":
    main()
