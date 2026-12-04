"""Phase 2 verification: verify zero group overlap, zero MD5 overlap,
zero remaining >=0.95 cross-class conflicts, and leak-score integrity.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ai.splits.build_splits import compute_5view_similarity_matrix


def verify_splits(
    splits_dir: Path = Path("ai/splits"),
    embeddings_npy: Path = Path("ai/dataset/embeddings.npy"),
    index_csv: Path = Path("ai/dataset/embeddings_index.csv"),
) -> None:
    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")

    # 1. Zero group overlap across splits
    g_tr = set(train_df["group_id"].tolist())
    g_va = set(val_df["group_id"].tolist())
    g_te = set(test_df["group_id"].tolist())
    assert len(g_tr & g_va) == 0, f"Group overlap train-val: {len(g_tr & g_va)}"
    assert len(g_tr & g_te) == 0, f"Group overlap train-test: {len(g_tr & g_te)}"
    assert len(g_va & g_te) == 0, f"Group overlap val-test: {len(g_va & g_te)}"
    print(f"[PASS] Zero group overlap: train={len(g_tr)} groups, val={len(g_va)} groups, test={len(g_te)} groups.")

    # 2. Zero MD5 or image_id overlap across splits
    for col in ["md5", "image_id"]:
        s_tr = set(train_df[col].tolist())
        s_va = set(val_df[col].tolist())
        s_te = set(test_df[col].tolist())
        assert len(s_tr & s_va) == 0, f"{col} overlap train-val"
        assert len(s_tr & s_te) == 0, f"{col} overlap train-test"
        assert len(s_va & s_te) == 0, f"{col} overlap val-test"
    print("[PASS] Zero image_id and MD5 overlap across train/val/test.")

    # 3. Verify all cached image paths exist
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        missing = [p for p in df["path"] if not Path(p).exists()]
        assert len(missing) == 0, f"Missing {len(missing)} cached images in {name}"
    print("[PASS] All split image paths exist in 256x256 cache.")

    # 4. Verify leak bins match leak scores
    for name, df in [("val", val_df), ("test", test_df)]:
        for _, r in df.iterrows():
            sc = float(r["leak_score"])
            b = str(r["leak_bin"])
            expected = "low" if sc < 0.85 else ("mid" if sc < 0.90 else "high")
            assert b == expected, f"Leak bin mismatch in {name}: score={sc}, bin={b}"
    print("[PASS] Leak bins match leak scores in val and test.")

    # 5. Verify no cross-class pair >= 0.95 remains in final set
    idx_df = pd.read_csv(index_csv)
    embs = np.load(embeddings_npy)
    id_to_emb_pos = {int(r["image_id"]): int(r["emb_idx"]) for _, r in idx_df.iterrows()}
    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    emb_positions = np.array([id_to_emb_pos[int(i)] for i in all_df["image_id"]], dtype=int)
    sub_embs = embs[emb_positions]
    classes = all_df["class_idx"].to_numpy(dtype=int)

    for c1 in range(6):
        i1 = np.where(classes == c1)[0]
        for c2 in range(c1 + 1, 6):
            i2 = np.where(classes == c2)[0]
            sim = compute_5view_similarity_matrix(sub_embs[i1], sub_embs[i2])
            max_s = float(np.max(sim))
            assert max_s < 0.95, f"Remaining cross-class conflict >= 0.95 between {c1} and {c2}: {max_s}"
    print("[PASS] Zero remaining cross-class DINOv2 pairs >= 0.95.")

    summary = json.loads((splits_dir / "split_summary.json").read_text(encoding="utf-8"))
    print(
        f"[PASS] Split sizes: train={summary['subset_class_counts']['train']['total']}, "
        f"val={summary['subset_class_counts']['val']['total']}, "
        f"test={summary['subset_class_counts']['test']['total']}"
    )


if __name__ == "__main__":
    verify_splits()
