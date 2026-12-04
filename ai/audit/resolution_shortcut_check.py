"""Phase 1/2: Resolution shortcut check using shallow DecisionTree with grouped CV."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier


def evaluate_resolution_shortcut(
    manifest_csv: Path,
    group_col: str = "phash_group_id",
    max_depth: int = 5,
    n_splits: int = 7,
    seed: int = 42,
    output_json: Path | None = None,
) -> dict[str, Any]:
    df = pd.read_csv(manifest_csv)
    required = {"width", "height", "aspect_ratio", "class_idx", group_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns {missing}: {manifest_csv}")

    X = df[["width", "height", "aspect_ratio"]].to_numpy(dtype=np.float64)
    y = df["class_idx"].to_numpy(dtype=int)
    groups = df[group_col].to_numpy()

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tree_accs: list[float] = []
    maj_accs: list[float] = []

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y, groups)):
        clf = DecisionTreeClassifier(max_depth=max_depth, random_state=seed)
        clf.fit(X[train_idx], y[train_idx])
        preds = clf.predict(X[val_idx])
        tree_accs.append(float(accuracy_score(y[val_idx], preds)))

        # Majority class from training fold
        vals, counts = np.unique(y[train_idx], return_counts=True)
        maj_class = int(vals[np.argmax(counts)])
        maj_preds = np.full(len(val_idx), maj_class, dtype=int)
        maj_accs.append(float(accuracy_score(y[val_idx], maj_preds)))

    # Global majority baseline as well
    vals, counts = np.unique(y, return_counts=True)
    global_majority_acc = float(np.max(counts) / len(y))

    result = {
        "manifest_csv": str(manifest_csv),
        "n_images": int(len(df)),
        "group_col": group_col,
        "n_groups": int(df[group_col].nunique()),
        "max_depth": max_depth,
        "n_splits": n_splits,
        "seed": seed,
        "decision_tree_cv_accuracy_mean": float(np.mean(tree_accs)),
        "decision_tree_cv_accuracy_std": float(np.std(tree_accs, ddof=1)),
        "majority_baseline_cv_accuracy_mean": float(np.mean(maj_accs)),
        "global_majority_class_accuracy": global_majority_acc,
        "fold_tree_accuracies": tree_accs,
        "fold_majority_accuracies": maj_accs,
        "note": "Interpolation artifacts from resizing to 256x256 were not tested.",
    }
    print(json.dumps(result, indent=2))
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Check image resolution shortcut with grouped CV.")
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=Path("ai/dataset/clean_md5_manifest.csv"),
    )
    parser.add_argument("--group-col", type=str, default="phash_group_id")
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--n-splits", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("ai/evaluation/resolution_shortcut.json"),
    )
    args = parser.parse_args()
    evaluate_resolution_shortcut(
        manifest_csv=args.manifest_csv,
        group_col=args.group_col,
        max_depth=args.max_depth,
        n_splits=args.n_splits,
        seed=args.seed,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
