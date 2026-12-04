"""Phase 2: DINOv2 cross-class conflict removal, agglomerative group clustering,
StratifiedGroupKFold splitting, and leak-score stratification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold

from ai.dataset.constants import CANONICAL_CLASSES, CLASS_TO_IDX


def compute_5view_similarity_matrix(
    embs_a: np.ndarray,
    embs_b: np.ndarray,
    chunk_size: int = 1024,
) -> np.ndarray:
    """
    Compute symmetric 5-view max cosine similarity between set A (N_a, 5, D)
    and set B (N_b, 5, D).
    sim(i, j) = max( max_v <E_a[i,0], E_b[j,v]>, max_v <E_a[i,v], E_b[j,0]> )
    """
    n_a = embs_a.shape[0]
    n_b = embs_b.shape[0]
    sim = np.empty((n_a, n_b), dtype=np.float32)

    b0 = embs_b[:, 0, :].T  # (D, N_b)
    b_all = [embs_b[:, v, :].T for v in range(5)]

    for start in range(0, n_a, chunk_size):
        end = min(start + chunk_size, n_a)
        a0 = embs_a[start:end, 0, :]  # (c, D)
        block_max = a0 @ b_all[0]
        for v in range(1, 5):
            np.maximum(block_max, a0 @ b_all[v], out=block_max)
        for v in range(1, 5):
            av = embs_a[start:end, v, :]
            np.maximum(block_max, av @ b0, out=block_max)
        sim[start:end, :] = block_max
    return sim


def find_and_remove_cross_class_conflicts(
    df: pd.DataFrame,
    embs: np.ndarray,
    sim_threshold: float = 0.95,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Remove ALL images participating in any cross-class pair with 5-view similarity >= threshold."""
    classes = df["class_idx"].to_numpy(dtype=int)
    n = len(df)
    conflicted = np.zeros(n, dtype=bool)
    conflict_pairs: list[dict[str, Any]] = []

    # Compare each class c1 against c2 > c1 to avoid redundant work
    for c1 in range(len(CANONICAL_CLASSES)):
        idx1 = np.where(classes == c1)[0]
        if len(idx1) == 0:
            continue
        for c2 in range(c1 + 1, len(CANONICAL_CLASSES)):
            idx2 = np.where(classes == c2)[0]
            if len(idx2) == 0:
                continue
            sim = compute_5view_similarity_matrix(embs[idx1], embs[idx2])
            r_idx, c_idx = np.where(sim >= sim_threshold)
            for ri, ci in zip(r_idx, c_idx):
                i_glob = int(idx1[ri])
                j_glob = int(idx2[ci])
                conflicted[i_glob] = True
                conflicted[j_glob] = True
                conflict_pairs.append(
                    {
                        "image_id_a": int(df.loc[i_glob, "image_id"]),
                        "class_a": str(df.loc[i_glob, "class_name"]),
                        "rel_path_a": str(df.loc[i_glob, "rel_path"]),
                        "image_id_b": int(df.loc[j_glob, "image_id"]),
                        "class_b": str(df.loc[j_glob, "class_name"]),
                        "rel_path_b": str(df.loc[j_glob, "rel_path"]),
                        "similarity": float(sim[ri, ci]),
                    }
                )

    keep_mask = ~conflicted
    clean_df = df.loc[keep_mask].reset_index(drop=True)
    clean_embs = embs[keep_mask]

    stats = {
        "similarity_threshold": sim_threshold,
        "input_images": int(n),
        "conflict_pairs_found": int(len(conflict_pairs)),
        "images_removed": int(conflicted.sum()),
        "remaining_images": int(len(clean_df)),
        "sample_conflict_pairs": conflict_pairs[:30],
    }
    return clean_df, clean_embs, stats


def cluster_within_classes(
    df: pd.DataFrame,
    embs: np.ndarray,
    sim_threshold: float = 0.88,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Average-linkage agglomerative clustering within each class at cosine similarity >= sim_threshold."""
    dist_threshold = 1.0 - sim_threshold
    group_ids = np.full(len(df), -1, dtype=int)
    next_group_id = 0
    per_class_groups: dict[str, dict[str, int]] = {}

    for cls_name in CANONICAL_CLASSES:
        cls_idx = CLASS_TO_IDX[cls_name]
        mask = (df["class_idx"].to_numpy() == cls_idx)
        indices = np.where(mask)[0]
        n_cls = len(indices)
        if n_cls == 0:
            continue
        if n_cls == 1:
            group_ids[indices[0]] = next_group_id
            next_group_id += 1
            per_class_groups[cls_name] = {"images": 1, "groups": 1, "largest_group": 1}
            continue

        sim_c = compute_5view_similarity_matrix(embs[indices], embs[indices])
        # Enforce exact symmetry and zero diagonal for precomputed distance
        sim_c = np.maximum(sim_c, sim_c.T)
        dist_c = np.clip(1.0 - sim_c, 0.0, 2.0)
        np.fill_diagonal(dist_c, 0.0)

        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="precomputed",
            linkage="average",
            distance_threshold=dist_threshold,
        )
        labels = clustering.fit_predict(dist_c)
        unique_labels, counts = np.unique(labels, return_counts=True)
        for loc_i, lbl in enumerate(labels):
            group_ids[indices[loc_i]] = next_group_id + int(lbl)
        next_group_id += int(len(unique_labels))
        per_class_groups[cls_name] = {
            "images": int(n_cls),
            "groups": int(len(unique_labels)),
            "largest_group": int(counts.max()),
        }

    out_df = df.copy()
    out_df["group_id"] = group_ids
    _, all_counts = np.unique(group_ids, return_counts=True)
    cluster_stats = {
        "linkage": "average",
        "similarity_threshold": sim_threshold,
        "distance_threshold": dist_threshold,
        "total_groups": int(len(all_counts)),
        "largest_group_size": int(all_counts.max()),
        "median_group_size": float(np.median(all_counts)),
        "singleton_groups": int((all_counts == 1).sum()),
        "per_class_groups": per_class_groups,
    }
    return out_df, cluster_stats


def assign_leak_bin(score: float) -> str:
    if score < 0.85:
        return "low"
    if score < 0.90:
        return "mid"
    return "high"


def save_leak_sample_visual(
    sample_df: pd.DataFrame,
    out_img: Path,
    max_pairs: int = 8,
) -> None:
    if sample_df.empty:
        return
    show = sample_df.head(max_pairs)
    n = len(show)
    fig, axes = plt.subplots(n, 2, figsize=(7, 2.6 * n))
    if n == 1:
        axes = np.array([axes])
    for row_i, (_, r) in enumerate(show.iterrows()):
        with Image.open(r["test_path"]) as im_t:
            axes[row_i, 0].imshow(im_t.convert("RGB"))
        axes[row_i, 0].set_title(f"TEST ({r['class']})\nsim={r['similarity']:.3f}", fontsize=9)
        axes[row_i, 0].axis("off")

        with Image.open(r["train_path"]) as im_tr:
            axes[row_i, 1].imshow(im_tr.convert("RGB"))
        axes[row_i, 1].set_title(f"CLOSEST TRAIN ({r['class']})\ngrp {r['test_group_id']} vs {r['train_group_id']}", fontsize=9)
        axes[row_i, 1].axis("off")

    plt.suptitle("Sample Test-Train Same-Class Pairs (Similarity 0.85-0.93)", fontsize=11, y=1.01)
    plt.tight_layout()
    out_img.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_img, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_splits(
    embeddings_npy: Path,
    index_csv: Path,
    splits_dir: Path,
    eval_dir: Path,
    conflict_threshold: float = 0.95,
    cluster_threshold: float = 0.88,
    n_folds: int = 7,
    seed: int = 42,
    test_fold: int = 0,
    val_fold: int = 1,
) -> dict[str, Any]:
    raw_df = pd.read_csv(index_csv)
    raw_embs = np.load(embeddings_npy)
    assert len(raw_df) == raw_embs.shape[0], "Index CSV and embeddings.npy length mismatch!"

    clean_df, clean_embs, conflict_stats = find_and_remove_cross_class_conflicts(
        raw_df, raw_embs, sim_threshold=conflict_threshold
    )
    grouped_df, cluster_stats = cluster_within_classes(
        clean_df, clean_embs, sim_threshold=cluster_threshold
    )

    X_dummy = np.zeros((len(grouped_df), 1), dtype=np.float32)
    y = grouped_df["class_idx"].to_numpy(dtype=int)
    groups = grouped_df["group_id"].to_numpy(dtype=int)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_ids = np.full(len(grouped_df), -1, dtype=int)
    for f_idx, (_, val_indices) in enumerate(sgkf.split(X_dummy, y, groups)):
        fold_ids[val_indices] = f_idx

    grouped_df["fold"] = fold_ids
    test_mask = fold_ids == test_fold
    val_mask = fold_ids == val_fold
    train_mask = ~(test_mask | val_mask)

    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]

    # Compute same-class leak scores for val and test, plus any-class max sim for test
    leak_scores = np.zeros(len(grouped_df), dtype=np.float32)
    leak_bins = np.array(["train"] * len(grouped_df), dtype=object)

    # Track closest same-class train index for test items for 0.85-0.93 inspection sampling
    test_closest_train_idx: dict[int, tuple[int, float]] = {}

    for cls_name in CANONICAL_CLASSES:
        c = CLASS_TO_IDX[cls_name]
        tr_c = train_idx[y[train_idx] == c]
        for eval_indices, is_test in [(val_idx, False), (test_idx, True)]:
            ev_c = eval_indices[y[eval_indices] == c]
            if len(ev_c) == 0 or len(tr_c) == 0:
                continue
            sim_mat = compute_5view_similarity_matrix(clean_embs[ev_c], clean_embs[tr_c])
            best_pos = np.argmax(sim_mat, axis=1)
            max_sims = sim_mat[np.arange(len(ev_c)), best_pos]
            for k, g_idx in enumerate(ev_c):
                sc = float(max_sims[k])
                leak_scores[g_idx] = sc
                leak_bins[g_idx] = assign_leak_bin(sc)
                if is_test:
                    test_closest_train_idx[int(g_idx)] = (int(tr_c[best_pos[k]]), sc)

    # Test similarity to ANY training image (any class)
    sim_test_any_train = compute_5view_similarity_matrix(clean_embs[test_idx], clean_embs[train_idx])
    max_any_train_sim_test = np.max(sim_test_any_train, axis=1)
    test_any_ge_95 = float(np.mean(max_any_train_sim_test >= 0.95))

    test_same_scores = leak_scores[test_idx]
    test_same_ge_92 = float(np.mean(test_same_scores >= 0.92))
    test_same_ge_90 = float(np.mean(test_same_scores >= 0.90))

    # Build formatted split DataFrames per SRS Section 3.8
    out_df = pd.DataFrame(
        {
            "image_id": grouped_df["image_id"].astype(int),
            "path": grouped_df["cached_path"].astype(str),
            "raw_rel_path": grouped_df["rel_path"].astype(str),
            "md5": grouped_df["md5"].astype(str),
            "class": grouped_df["class_name"].astype(str),
            "class_idx": grouped_df["class_idx"].astype(int),
            "group_id": grouped_df["group_id"].astype(int),
            "leak_score": leak_scores.astype(float),
            "leak_bin": leak_bins.astype(str),
            "width": grouped_df["width"].astype(int),
            "height": grouped_df["height"].astype(int),
            "aspect_ratio": grouped_df["aspect_ratio"].astype(float),
        }
    )

    splits_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    train_df = out_df.iloc[train_idx].reset_index(drop=True)
    val_df = out_df.iloc[val_idx].reset_index(drop=True)
    test_df = out_df.iloc[test_idx].reset_index(drop=True)

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)
    out_df.to_csv(splits_dir / "all_cleaned_grouped.csv", index=False)

    # Save sample of test-train pairs with similarity 0.85-0.93 for visual inspection
    sample_rows = []
    for t_gidx, (tr_gidx, sc) in test_closest_train_idx.items():
        if 0.85 <= sc <= 0.93:
            sample_rows.append(
                {
                    "class": str(out_df.loc[t_gidx, "class"]),
                    "similarity": round(sc, 6),
                    "test_image_id": int(out_df.loc[t_gidx, "image_id"]),
                    "test_group_id": int(out_df.loc[t_gidx, "group_id"]),
                    "test_path": str(out_df.loc[t_gidx, "path"]),
                    "test_raw_rel_path": str(out_df.loc[t_gidx, "raw_rel_path"]),
                    "train_image_id": int(out_df.loc[tr_gidx, "image_id"]),
                    "train_group_id": int(out_df.loc[tr_gidx, "group_id"]),
                    "train_path": str(out_df.loc[tr_gidx, "path"]),
                    "train_raw_rel_path": str(out_df.loc[tr_gidx, "raw_rel_path"]),
                }
            )
    sample_df = pd.DataFrame(sample_rows)
    if not sample_df.empty:
        sample_df = sample_df.sort_values("similarity", ascending=False).reset_index(drop=True)
    sample_csv = eval_dir / "test_train_leak_sample.csv"
    sample_df.head(50).to_csv(sample_csv, index=False)
    save_leak_sample_visual(sample_df.head(8), eval_dir / "leak_sample_pairs.png", max_pairs=8)

    # Per-subset class counts and leak bin counts
    subset_class_counts = {}
    for name, sub_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        subset_class_counts[name] = {
            cls: int((sub_df["class"] == cls).sum()) for cls in CANONICAL_CLASSES
        }
        subset_class_counts[name]["total"] = int(len(sub_df))

    leak_bin_counts = {}
    for name, sub_df in [("val", val_df), ("test", test_df)]:
        leak_bin_counts[name] = {
            b: int((sub_df["leak_bin"] == b).sum()) for b in ["low", "mid", "high"]
        }

    summary = {
        "seed": seed,
        "n_folds": n_folds,
        "test_fold": test_fold,
        "val_fold": val_fold,
        "dinov2_conflict_audit": conflict_stats,
        "clustering": cluster_stats,
        "subset_class_counts": subset_class_counts,
        "leak_bin_counts": leak_bin_counts,
        "test_any_train_sim_ge_095_share": round(test_any_ge_95, 6),
        "test_any_train_sim_ge_095_count": int(np.sum(max_any_train_sim_test >= 0.95)),
        "test_same_train_sim_ge_092_share": round(test_same_ge_92, 6),
        "test_same_train_sim_ge_090_share": round(test_same_ge_90, 6),
        "leak_sample_085_093_count": int(len(sample_df)),
    }
    summary_path = splits_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (eval_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leakage-aware group splits from DINOv2 embeddings.")
    parser.add_argument("--embeddings", type=Path, default=Path("ai/dataset/embeddings.npy"))
    parser.add_argument("--index-csv", type=Path, default=Path("ai/dataset/embeddings_index.csv"))
    parser.add_argument("--splits-dir", type=Path, default=Path("ai/splits"))
    parser.add_argument("--eval-dir", type=Path, default=Path("ai/evaluation"))
    parser.add_argument("--conflict-threshold", type=float, default=0.95)
    parser.add_argument("--cluster-threshold", type=float, default=0.88)
    parser.add_argument("--n-folds", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-fold", type=int, default=0)
    parser.add_argument("--val-fold", type=int, default=1)
    args = parser.parse_args()
    build_splits(
        embeddings_npy=args.embeddings,
        index_csv=args.index_csv,
        splits_dir=args.splits_dir,
        eval_dir=args.eval_dir,
        conflict_threshold=args.conflict_threshold,
        cluster_threshold=args.cluster_threshold,
        n_folds=args.n_folds,
        seed=args.seed,
        test_fold=args.test_fold,
        val_fold=args.val_fold,
    )


if __name__ == "__main__":
    main()
