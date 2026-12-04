"""Verification script for Phase 1: MD5 & pHash fixture tests + output artifact checks."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ai.audit.run_audit import compute_md5, deduplicate_exact_md5, find_phash_near_duplicates, phash_to_uint64
import imagehash


def test_md5_and_phash_fixtures() -> None:
    """Verify MD5 exact duplicate, cross-class removal, and pHash near-duplicate detection on fixtures."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # Create base gradient image A
        img_a = Image.new("RGB", (128, 128), (240, 200, 200))
        draw = ImageDraw.Draw(img_a)
        draw.rectangle([20, 20, 100, 100], fill=(180, 30, 50))
        draw.ellipse([40, 40, 80, 80], fill=(255, 255, 100))

        # Exact copy of A under same class
        p1 = tmp_dir / "a1.png"
        p2 = tmp_dir / "a2.png"
        img_a.save(p1)
        img_a.save(p2)

        # Cross-class exact duplicate image B
        img_b = Image.new("RGB", (128, 128), (10, 50, 200))
        ImageDraw.Draw(img_b).line([(0, 0), (127, 127)], fill=(255, 255, 255), width=8)
        p3 = tmp_dir / "b_cls0.png"
        p4 = tmp_dir / "b_cls1.png"
        img_b.save(p3)
        img_b.save(p4)

        # Near-duplicate of A (slight brightness / 1px shift)
        arr = np.array(img_a, dtype=np.int16)
        arr_nd = np.clip(arr + 4, 0, 255).astype(np.uint8)
        p5 = tmp_dir / "a_near.png"
        Image.fromarray(arr_nd).save(p5)

        rows = []
        for idx, (p, cls_name, cls_idx) in enumerate(
            [
                (p1, "Calculus", 0),
                (p2, "Calculus", 0),
                (p3, "Calculus", 0),
                (p4, "Caries", 1),
                (p5, "Caries", 1),
            ]
        ):
            with Image.open(p) as im:
                ph = imagehash.phash(im.convert("RGB"), hash_size=8)
                rows.append(
                    {
                        "rel_path": p.name,
                        "abs_path": str(p),
                        "raw_folder": cls_name,
                        "class_name": cls_name,
                        "class_idx": cls_idx,
                        "is_augmented_subfolder": False,
                        "md5": compute_md5(p),
                        "phash_hex": str(ph),
                        "phash_u64": np.uint64(phash_to_uint64(ph)),
                        "width": 128,
                        "height": 128,
                        "aspect_ratio": 1.0,
                    }
                )
        df = pd.DataFrame(rows)
        clean_df, md5_stats = deduplicate_exact_md5(df)
        assert md5_stats["cross_class_exact_images_removed"] == 2, md5_stats
        assert md5_stats["same_class_redundant_copies_removed"] == 1, md5_stats
        assert len(clean_df) == 2, f"Expected 2 remaining, got {len(clean_df)}"

        phash_stats, _, _ = find_phash_near_duplicates(clean_df, hamming_threshold=6)
        assert phash_stats["total_near_duplicate_pairs"] == 1, phash_stats
        assert phash_stats["cross_class_near_duplicate_pairs"] == 1, phash_stats


def verify_phase1_outputs(
    audit_csv: Path = Path("ai/evaluation/audit.csv"),
    audit_summary_json: Path = Path("ai/evaluation/audit_summary.json"),
    manifest_csv: Path = Path("ai/dataset/clean_md5_manifest.csv"),
    shortcut_json: Path = Path("ai/evaluation/resolution_shortcut.json"),
) -> None:
    test_md5_and_phash_fixtures()
    print("[PASS] Fixture test: MD5 exact dedup, cross-class conflict removal, pHash near-dup detection.")

    for p in [audit_csv, audit_summary_json, manifest_csv, shortcut_json]:
        assert p.exists(), f"Missing Phase 1 output: {p}"

    df = pd.read_csv(manifest_csv)
    assert df["md5"].is_unique, "clean_md5_manifest.csv must have unique MD5 hashes!"
    assert "cached_path" in df.columns, "cached_path column missing; run cache_images.py"
    missing_cache = [p for p in df["cached_path"] if not Path(p).exists()]
    assert len(missing_cache) == 0, f"Missing {len(missing_cache)} cached 256x256 images!"

    summary = json.loads(audit_summary_json.read_text(encoding="utf-8"))
    shortcut = json.loads(shortcut_json.read_text(encoding="utf-8"))
    print(f"[PASS] Manifest verified: {len(df)} unique-MD5 images, all 256x256 cached files exist.")
    print(
        f"[PASS] Audit summary: raw={summary['md5_audit']['total_raw_images']}, "
        f"after_md5={summary['md5_audit']['remaining_after_md5_dedup']}, "
        f"phash_near_dup_imgs={summary['phash_audit']['images_with_near_duplicate']}"
    )
    print(
        f"[PASS] Resolution shortcut: tree_acc={shortcut['decision_tree_cv_accuracy_mean']:.4f} "
        f"vs majority={shortcut['majority_baseline_cv_accuracy_mean']:.4f}"
    )


if __name__ == "__main__":
    verify_phase1_outputs()
