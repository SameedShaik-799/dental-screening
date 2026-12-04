"""Download the Kaggle Oral Diseases dataset into ai/dataset/raw."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def download_oral_diseases(target_dir: Path) -> Path:
    import kagglehub

    cached_path = Path(kagglehub.dataset_download("salmansajid05/oral-diseases"))
    print(f"Downloaded/cached at: {cached_path}")
    target_dir.mkdir(parents=True, exist_ok=True)
    # Copy contents into target_dir if target_dir is empty
    if any(target_dir.iterdir()):
        print(f"Target directory {target_dir} already has files; skipping copy.")
        return target_dir
    for item in cached_path.iterdir():
        dest = target_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copy2(item, dest)
    print(f"Copied dataset into: {target_dir}")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Oral Diseases dataset from Kaggle.")
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=Path("ai/dataset/raw"),
        help="Destination directory for raw dataset.",
    )
    args = parser.parse_args()
    download_oral_diseases(args.target_dir)


if __name__ == "__main__":
    main()
