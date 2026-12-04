"""Resize cleaned dataset images to 256x256 RGB and cache them before training."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm


def _resize_one(src_path: Path, dst_path: Path, size: int) -> tuple[bool, str]:
    try:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.exists():
            return True, str(dst_path)
        with Image.open(src_path) as img:
            rgb = img.convert("RGB")
            resized = rgb.resize((size, size), Image.Resampling.BILINEAR)
            resized.save(dst_path, format="JPEG", quality=95)
        return True, str(dst_path)
    except Exception as exc:
        return False, f"{src_path}: {exc}"


def cache_resized_images(
    manifest_csv: Path,
    cache_dir: Path,
    size: int = 256,
    workers: int = 8,
    out_manifest: Path | None = None,
) -> Path:
    df = pd.read_csv(manifest_csv)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[int, Path, Path]] = []
    cached_rel_paths: list[str] = [""] * len(df)

    for idx, row in df.iterrows():
        src = Path(str(row["abs_path"]))
        rel_cache = Path(str(row["class_name"])) / f"{int(row['image_id']):06d}.jpg"
        dst = cache_dir / rel_cache
        cached_rel_paths[idx] = str(dst.resolve())
        tasks.append((int(idx), src, dst))

    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_resize_one, src, dst, size): idx for idx, src, dst in tasks}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Caching {size}x{size}"):
            ok, msg = fut.result()
            if not ok:
                errors.append(msg)

    if errors:
        raise RuntimeError(f"Failed caching {len(errors)} images. First 5: {errors[:5]}")

    df["cached_path"] = cached_rel_paths
    target_csv = out_manifest if out_manifest is not None else manifest_csv
    df.to_csv(target_csv, index=False)
    print(f"Cached {len(df)} images at {size}x{size} into {cache_dir} and updated {target_csv}")
    return target_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache resized 256x256 images before training.")
    parser.add_argument("--manifest-csv", type=Path, default=Path("ai/dataset/clean_md5_manifest.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path("ai/dataset/cache_256"))
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cache_resized_images(args.manifest_csv, args.cache_dir, args.size, args.workers)


if __name__ == "__main__":
    main()
