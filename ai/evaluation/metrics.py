"""Evaluation metrics: ECE, validation-only temperature scaling, group-bootstrap CIs,
per-class metrics, and leak-bin stratification.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) using equal-width confidence bins."""
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    n = len(labels)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = int(mask.sum())
        if count == 0:
            bins_info.append(
                {
                    "bin_idx": b,
                    "bin_low": float(lo),
                    "bin_high": float(hi),
                    "count": 0,
                    "avg_confidence": 0.0,
                    "avg_accuracy": 0.0,
                    "gap": 0.0,
                }
            )
            continue
        avg_conf = float(np.mean(confidences[mask]))
        avg_acc = float(np.mean(accuracies[mask]))
        gap = abs(avg_acc - avg_conf)
        ece += (count / n) * gap
        bins_info.append(
            {
                "bin_idx": b,
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": count,
                "avg_confidence": round(avg_conf, 6),
                "avg_accuracy": round(avg_acc, 6),
                "gap": round(gap, 6),
            }
        )

    return float(ece), bins_info


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit positive scalar temperature T > 0 on validation logits only by minimizing NLL."""
    n = len(val_labels)

    def nll(temp: float) -> float:
        scaled = val_logits / temp
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(n), val_labels]))

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def group_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """
    Compute 95% bootstrap confidence intervals for accuracy and macro-F1
    by resampling whole similarity groups (with replacement).
    """
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
    group_to_indices = {g: np.where(group_ids == g)[0] for g in unique_groups}
    n_groups = len(unique_groups)

    accs = np.empty(n_boot, dtype=np.float64)
    f1s = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        sampled_groups = rng.choice(unique_groups, size=n_groups, replace=True)
        idxs = np.concatenate([group_to_indices[g] for g in sampled_groups])
        yt = y_true[idxs]
        yp = y_pred[idxs]
        accs[b] = accuracy_score(yt, yp)
        f1s[b] = f1_score(yt, yp, average="macro", zero_division=0)

    return {
        "accuracy": {
            "ci95_low": round(float(np.percentile(accs, 2.5)), 6),
            "ci95_high": round(float(np.percentile(accs, 97.5)), 6),
        },
        "macro_f1": {
            "ci95_low": round(float(np.percentile(f1s, 2.5)), 6),
            "ci95_high": round(float(np.percentile(f1s, 97.5)), 6),
        },
    }


def evaluate_predictions(
    probs: np.ndarray,
    test_df: pd.DataFrame,
    class_names: list[str],
) -> dict[str, Any]:
    y_true = test_df["class_idx"].to_numpy(dtype=int)
    y_pred = np.argmax(probs, axis=1)
    group_ids = test_df["group_id"].to_numpy(dtype=int)
    leak_bins = test_df["leak_bin"].astype(str).to_numpy()
    num_classes = len(class_names)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(num_classes)), zero_division=0
    )

    # One-vs-rest ROC AUC per class
    roc_aucs: dict[str, float | None] = {}
    for c_idx, c_name in enumerate(class_names):
        y_bin = (y_true == c_idx).astype(int)
        if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
            roc_aucs[c_name] = None
        else:
            roc_aucs[c_name] = round(float(roc_auc_score(y_bin, probs[:, c_idx])), 6)

    per_class: dict[str, dict[str, Any]] = {}
    for c_idx, c_name in enumerate(class_names):
        per_class[c_name] = {
            "precision": round(float(prec[c_idx]), 6),
            "recall": round(float(rec[c_idx]), 6),
            "f1": round(float(f1[c_idx]), 6),
            "support": int(supp[c_idx]),
            "low_support_flag": bool(supp[c_idx] < 100),
            "ovr_roc_auc": roc_aucs[c_name],
        }

    cm_raw = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_raw.astype(np.float64), row_sums, out=np.zeros_like(cm_raw, dtype=np.float64), where=row_sums > 0)

    leak_bin_metrics: dict[str, dict[str, Any]] = {}
    for b_name in ["low", "mid", "high"]:
        mask = leak_bins == b_name
        cnt = int(mask.sum())
        if cnt == 0:
            leak_bin_metrics[b_name] = {"count": 0, "accuracy": None, "macro_f1": None}
        else:
            leak_bin_metrics[b_name] = {
                "count": cnt,
                "accuracy": round(float(accuracy_score(y_true[mask], y_pred[mask])), 6),
                "macro_f1": round(float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)), 6),
            }

    ece, ece_bins = compute_ece(probs, y_true, n_bins=10)
    ci = group_bootstrap_ci(y_true, y_pred, group_ids, n_boot=2000, seed=42)

    return {
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "bootstrap_95_ci": ci,
        "per_class": per_class,
        "leak_bin_metrics": leak_bin_metrics,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_row_norm": np.round(cm_norm, 6).tolist(),
        "ece": round(ece, 6),
        "ece_bins": ece_bins,
    }
