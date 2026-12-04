"""Phase 1: Exact duplicate (MD5), cross-class conflict, and near-duplicate (pHash) audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from ai.dataset.constants import CANONICAL_CLASSES, CLASS_TO_IDX

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Precomputed 8-bit popcount lookup table for fast Hamming distance on uint64 hashes
_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_md5(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def phash_to_uint64(ph: imagehash.ImageHash) -> int:
    """Convert an 8x8 ImageHash into a 64-bit unsigned integer."""
    bits = ph.hash.flatten().astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def collect_images(
    dataset_dir: Path,
    folder_to_class: dict[str, str],
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """Scan mapped class folders and collect image metadata, MD5, and 64-bit pHash."""
    records: list[dict[str, Any]] = []
    corrupt_records: list[dict[str, str]] = []

    for top_name in sorted(folder_to_class.keys()):
        class_name = folder_to_class[top_name]
        if class_name not in CLASS_TO_IDX:
            raise ValueError(f"Unknown canonical class '{class_name}' for folder '{top_name}'")
        class_idx = CLASS_TO_IDX[class_name]
        folder_path = dataset_dir / top_name
        if not folder_path.exists():
            raise FileNotFoundError(f"Mapped folder does not exist: {folder_path}")

        for dirpath, _, filenames in os.walk(folder_path):
            rel_dir = Path(dirpath).relative_to(folder_path)
            is_aug = any("aug" in part.lower() for part in rel_dir.parts)
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if fpath.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                rel_path = str(fpath.relative_to(dataset_dir)).replace("\\", "/")
                try:
                    with Image.open(fpath) as img:
                        width, height = img.size
                        rgb = img.convert("RGB")
                        ph = imagehash.phash(rgb, hash_size=8)
                        ph_hex = str(ph)
                        ph_u64 = phash_to_uint64(ph)
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    corrupt_records.append({"rel_path": rel_path, "error": str(exc)})
                    continue

                md5 = compute_md5(fpath)
                records.append(
                    {
                        "rel_path": rel_path,
                        "abs_path": str(fpath.resolve()),
                        "raw_folder": top_name,
                        "class_name": class_name,
                        "class_idx": class_idx,
                        "is_augmented_subfolder": is_aug,
                        "md5": md5,
                        "phash_hex": ph_hex,
                        "phash_u64": np.uint64(ph_u64),
                        "width": int(width),
                        "height": int(height),
                        "aspect_ratio": float(width) / float(height) if height > 0 else 0.0,
                    }
                )

    df = pd.DataFrame(records)
    return df, corrupt_records


def deduplicate_exact_md5(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Remove every image whose MD5 appears under >1 class label, and keep 1 copy
    of same-class exact duplicates (preferring non-augmented originals first).
    """
    md5_classes: dict[str, set[str]] = defaultdict(set)
    md5_indices: dict[str, list[int]] = defaultdict(list)

    for idx, row in df.iterrows():
        md5_classes[row["md5"]].add(row["class_name"])
        md5_indices[row["md5"]].append(int(idx))

    cross_class_md5s = {m for m, cls_set in md5_classes.items() if len(cls_set) > 1}

    keep_indices: list[int] = []
    cross_class_removed = 0
    same_class_redundant_removed = 0
    exact_duplicate_groups_same_class = 0

    for md5, idxs in md5_indices.items():
        if md5 in cross_class_md5s:
            cross_class_removed += len(idxs)
            continue
        if len(idxs) > 1:
            exact_duplicate_groups_same_class += 1
            same_class_redundant_removed += len(idxs) - 1
        # Deterministic selection: prefer non-augmented subfolder, then lexicographical rel_path
        chosen = sorted(
            idxs,
            key=lambda i: (bool(df.loc[i, "is_augmented_subfolder"]), str(df.loc[i, "rel_path"])),
        )[0]
        keep_indices.append(chosen)

    keep_indices.sort()
    clean_df = df.loc[keep_indices].reset_index(drop=True)

    total_raw = len(df)
    total_redundant_copies = sum(len(idxs) - 1 for idxs in md5_indices.values() if len(idxs) > 1)

    stats = {
        "total_raw_images": int(total_raw),
        "unique_md5_hashes": int(len(md5_indices)),
        "total_redundant_copies_beyond_unique": int(total_redundant_copies),
        "cross_class_exact_md5_hashes": int(len(cross_class_md5s)),
        "cross_class_exact_images_removed": int(cross_class_removed),
        "same_class_exact_duplicate_groups": int(exact_duplicate_groups_same_class),
        "same_class_redundant_copies_removed": int(same_class_redundant_removed),
        "remaining_after_md5_dedup": int(len(clean_df)),
    }
    return clean_df, stats


def find_phash_near_duplicates(
    df: pd.DataFrame,
    hamming_threshold: int = 6,
    chunk_size: int = 512,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compute all-pairs 64-bit pHash Hamming distance <= threshold in vectorized uint64 chunks."""
    hashes = df["phash_u64"].to_numpy(dtype=np.uint64)
    classes = df["class_name"].to_numpy()
    n = len(hashes)

    has_near_dup = np.zeros(n, dtype=bool)
    total_pairs = 0
    cross_class_pairs = 0
    same_class_pairs = 0
    sample_pairs: list[dict[str, Any]] = []

    # Connected components via union-find on near-duplicate pairs (for Phase 1 resolution shortcut grouping)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        xor_block = np.bitwise_xor(hashes[start:end, None], hashes[None, :])
        # View uint64 array as 8 uint8 bytes per element and sum popcounts
        xor_bytes = xor_block.view(np.uint8).reshape(end - start, n, 8)
        dists = _POPCOUNT8[xor_bytes].sum(axis=2)

        for local_i in range(end - start):
            i = start + local_i
            # Only upper triangle j > i
            js = np.where(dists[local_i, i + 1 :] <= hamming_threshold)[0] + (i + 1)
            if len(js) == 0:
                continue
            has_near_dup[i] = True
            has_near_dup[js] = True
            for j in js:
                total_pairs += 1
                union(i, int(j))
                if classes[i] != classes[j]:
                    cross_class_pairs += 1
                    if len(sample_pairs) < 50:
                        sample_pairs.append(
                            {
                                "idx_a": int(i),
                                "idx_b": int(j),
                                "path_a": str(df.loc[i, "rel_path"]),
                                "class_a": str(classes[i]),
                                "path_b": str(df.loc[j, "rel_path"]),
                                "class_b": str(classes[j]),
                                "hamming_dist": int(dists[local_i, j]),
                            }
                        )
                else:
                    same_class_pairs += 1

    df_out = df.copy()
    df_out["has_phash_near_dup"] = has_near_dup
    df_out["phash_group_id"] = [find(i) for i in range(n)]

    per_class_rows: list[dict[str, Any]] = []
    for cls_name in CANONICAL_CLASSES:
        sub = df_out[df_out["class_name"] == cls_name]
        cnt = len(sub)
        nd_cnt = int(sub["has_phash_near_dup"].sum())
        per_class_rows.append(
            {
                "class_name": cls_name,
                "class_idx": CLASS_TO_IDX[cls_name],
                "images_after_md5": int(cnt),
                "images_with_near_dup": nd_cnt,
                "near_dup_share": round(nd_cnt / cnt, 6) if cnt > 0 else 0.0,
            }
        )

    per_class_df = pd.DataFrame(per_class_rows)
    phash_stats = {
        "hamming_threshold": hamming_threshold,
        "images_with_near_duplicate": int(has_near_dup.sum()),
        "total_near_duplicate_pairs": int(total_pairs),
        "same_class_near_duplicate_pairs": int(same_class_pairs),
        "cross_class_near_duplicate_pairs": int(cross_class_pairs),
        "sample_cross_class_pairs": sample_pairs[:20],
    }
    return phash_stats, per_class_df, df_out


def run_audit(
    dataset_dir: Path,
    folder_mapping_path: Path,
    eval_dir: Path,
    manifest_out: Path,
    hamming_threshold: int = 6,
) -> dict[str, Any]:
    folder_to_class: dict[str, str] = json.loads(folder_mapping_path.read_text(encoding="utf-8"))

    raw_df, corrupt_records = collect_images(dataset_dir, folder_to_class)
    raw_class_counts = {
        cls: int((raw_df["class_name"] == cls).sum()) for cls in CANONICAL_CLASSES
    }

    clean_df, md5_stats = deduplicate_exact_md5(raw_df)
    phash_stats_raw, per_class_raw_df, _ = find_phash_near_duplicates(
        raw_df, hamming_threshold=hamming_threshold
    )
    phash_stats, per_class_df, annotated_df = find_phash_near_duplicates(
        clean_df, hamming_threshold=hamming_threshold
    )

    raw_nd_map = {
        str(r["class_name"]): (int(r["images_with_near_dup"]), float(r["near_dup_share"]))
        for _, r in per_class_raw_df.iterrows()
    }

    # Combine raw counts + post-MD5 + near-dup stats into audit.csv
    audit_rows = []
    for _, row in per_class_df.iterrows():
        cls = str(row["class_name"])
        raw_nd_cnt, _ = raw_nd_map.get(cls, (0, 0.0))
        raw_total = raw_class_counts.get(cls, 0)
        audit_rows.append(
            {
                "class_idx": int(row["class_idx"]),
                "class_name": cls,
                "raw_images": raw_total,
                "raw_images_with_phash_near_dup": raw_nd_cnt,
                "raw_phash_near_dup_share": round(raw_nd_cnt / raw_total, 6) if raw_total > 0 else 0.0,
                "images_after_md5": int(row["images_after_md5"]),
                "removed_in_md5_dedup": raw_total - int(row["images_after_md5"]),
                "images_with_phash_near_dup": int(row["images_with_near_dup"]),
                "phash_near_dup_share": float(row["near_dup_share"]),
            }
        )
    audit_df = pd.DataFrame(audit_rows)

    eval_dir.mkdir(parents=True, exist_ok=True)
    audit_csv_path = eval_dir / "audit.csv"
    audit_df.to_csv(audit_csv_path, index=False)

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    # Save uint64 as string in CSV for exact round-trip
    save_df = annotated_df.copy()
    save_df["phash_u64"] = save_df["phash_u64"].astype(str)
    save_df.insert(0, "image_id", np.arange(len(save_df)))
    save_df.to_csv(manifest_out, index=False)

    summary = {
        "dataset_dir": str(dataset_dir.resolve()),
        "folder_mapping": folder_to_class,
        "corrupt_images_count": len(corrupt_records),
        "corrupt_images": corrupt_records,
        "raw_class_counts": raw_class_counts,
        "md5_audit": md5_stats,
        "phash_audit_raw": phash_stats_raw,
        "phash_audit": phash_stats,
        "per_class_audit": audit_rows,
    }
    summary_path = eval_dir / "audit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved audit CSV to {audit_csv_path}")
    print(f"Saved audit summary JSON to {summary_path}")
    print(f"Saved clean MD5 manifest ({len(save_df)} images) to {manifest_out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 1 MD5 and pHash dataset audit.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(os.environ.get("DATASET_DIR", "ai/dataset/raw")),
    )
    parser.add_argument(
        "--folder-mapping",
        type=Path,
        default=Path("ai/dataset/folder_mapping.json"),
    )
    parser.add_argument("--eval-dir", type=Path, default=Path("ai/evaluation"))
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("ai/dataset/clean_md5_manifest.csv"),
    )
    parser.add_argument("--hamming-threshold", type=int, default=6)
    args = parser.parse_args()
    run_audit(
        dataset_dir=args.dataset_dir,
        folder_mapping_path=args.folder_mapping,
        eval_dir=args.eval_dir,
        manifest_out=args.manifest_out,
        hamming_threshold=args.hamming_threshold,
    )


if __name__ == "__main__":
    main()
