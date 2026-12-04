"""Phase 4 plotting utilities for all SRS Section 5.3 figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve


def plot_pipeline_overview(
    audit_summary: dict[str, Any],
    split_summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.axis("off")

    n_raw = audit_summary["md5_audit"]["total_raw_images"]
    n_md5 = audit_summary["md5_audit"]["remaining_after_md5_dedup"]
    n_dinov2 = split_summary["dinov2_conflict_audit"]["remaining_images"]
    n_groups = split_summary["clustering"]["total_groups"]
    n_tr = split_summary["subset_class_counts"]["train"]["total"]
    n_va = split_summary["subset_class_counts"]["val"]["total"]
    n_te = split_summary["subset_class_counts"]["test"]["total"]

    boxes = [
        ("1. Raw Dataset", f"{n_raw:,} images\n6 class folders\n(YOLO excluded)", "#e2e8f0"),
        ("2. MD5 Dedup", f"{n_md5:,} images\nCross-class & exact\nduplicates removed", "#dbeafe"),
        ("3. DINOv2 Filter", f"{n_dinov2:,} images\n5-view sim >= 0.95\nconflicts removed", "#e0e7ff"),
        ("4. Group Split", f"{n_groups:,} groups\nTrain {n_tr:,} | Val {n_va:,}\nTest {n_te:,}", "#dcfce7"),
        ("5. ConvNeXt Recipe", "EMA (0.998) + CutMix\n+ DropPath (0.1)\n15 ep, LR 2e-4", "#fef3c7"),
        ("6. Eval & Deploy", "Temp Scaling (Val)\nLeak-Bin Eval + ECE\nFlask + React App", "#fce7f3"),
    ]

    x_positions = np.linspace(0.02, 0.84, len(boxes))
    box_w = 0.14
    for i, (title, body, color) in enumerate(boxes):
        x = float(x_positions[i])
        rect = patches.FancyBboxPatch(
            (x, 0.22),
            box_w,
            0.56,
            boxstyle="round,pad=0.02,rounding_size=0.02",
            facecolor=color,
            edgecolor="#334155",
            linewidth=1.3,
        )
        ax.add_patch(rect)
        ax.text(x + box_w / 2, 0.65, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.text(x + box_w / 2, 0.42, body, ha="center", va="center", fontsize=8, color="#1e293b")
        if i < len(boxes) - 1:
            x_next = float(x_positions[i + 1])
            ax.annotate(
                "",
                xy=(x_next - 0.008, 0.5),
                xytext=(x + box_w + 0.015, 0.5),
                arrowprops=dict(arrowstyle="->", lw=1.6, color="#475569"),
            )

    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.0)
    plt.title("Leakage-Aware Dental Screening Pipeline Overview", fontsize=12, fontweight="bold", pad=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    models_cms: list[tuple[str, np.ndarray]],
    class_names: list[str],
    out_path: Path,
) -> None:
    n = len(models_cms)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 5.2 * rows))
    axes = np.atleast_2d(axes)
    display_labels = [f"{c}*" if c == "Calculus" else c for c in class_names]

    for idx, (label, cm_norm) in enumerate(models_cms):
        r, c = divmod(idx, cols)
        ax = axes[r, c]
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=display_labels,
            yticklabels=display_labels,
            ax=ax,
            cbar=False,
        )
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].axis("off")

    plt.suptitle("Row-Normalized Confusion Matrices (*Calculus has smallest test support)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_per_class_f1(
    model_results: list[tuple[str, dict[str, Any]]],
    class_names: list[str],
    out_path: Path,
) -> None:
    x = np.arange(len(class_names))
    width = 0.8 / max(1, len(model_results))
    fig, ax = plt.subplots(figsize=(11, 5))

    for i, (label, res) in enumerate(model_results):
        f1s = [res["per_class"][c]["f1"] for c in class_names]
        offset = (i - (len(model_results) - 1) / 2) * width
        bars = ax.bar(x + offset, f1s, width, label=label)
        for bar, val in zip(bars, f1s):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)

    display_labels = [f"{c}*\n(n={model_results[0][1]['per_class'][c]['support']})" if c == "Calculus" else f"{c}\n(n={model_results[0][1]['per_class'][c]['support']})" for c in class_names]
    ax.set_xticks(x)
    ax.set_xticklabels(display_labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score Comparison (*low test support)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_leak_bin_accuracy(
    model_results: list[tuple[str, dict[str, Any]]],
    out_path: Path,
) -> None:
    bins = ["low", "mid", "high"]
    x = np.arange(len(bins))
    width = 0.8 / max(1, len(model_results))
    fig, ax = plt.subplots(figsize=(9.5, 4.8))

    for i, (label, res) in enumerate(model_results):
        accs = [res["leak_bin_metrics"][b]["accuracy"] or 0.0 for b in bins]
        offset = (i - (len(model_results) - 1) / 2) * width
        bars = ax.bar(x + offset, accs, width, label=label)
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    bin_labels = [
        f"Low (<0.85)\nn={model_results[0][1]['leak_bin_metrics']['low']['count']}",
        f"Mid (0.85-0.90)\nn={model_results[0][1]['leak_bin_metrics']['mid']['count']}",
        f"High (>=0.90)\nn={model_results[0][1]['leak_bin_metrics']['high']['count']}",
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Leak-Stratified Test Accuracy by Same-Class Training Similarity Bin", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for c_idx, c_name in enumerate(class_names):
        y_bin = (y_true == c_idx).astype(int)
        fpr, tpr, _ = roc_curve(y_bin, probs[:, c_idx])
        roc_auc = auc(fpr, tpr)
        lbl = f"{c_name}* (AUC={roc_auc:.3f})" if c_name == "Calculus" else f"{c_name} (AUC={roc_auc:.3f})"
        ax.plot(fpr, tpr, lw=2, label=lbl)

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    before_bins: list[dict[str, float]],
    before_ece: float,
    after_bins: list[dict[str, float]],
    after_ece: float,
    temp: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, bins_info, title in [
        (axes[0], before_bins, f"Before Temperature Scaling\nECE = {before_ece:.4f}"),
        (axes[1], after_bins, f"After Temperature Scaling (T = {temp:.3f})\nECE = {after_ece:.4f}"),
    ]:
        centers = [(b["bin_low"] + b["bin_high"]) / 2 for b in bins_info]
        accs = [b["avg_accuracy"] for b in bins_info]
        confs = [b["avg_confidence"] for b in bins_info]
        counts = [b["count"] for b in bins_info]

        ax.bar(centers, accs, width=0.09, alpha=0.75, edgecolor="#1e3a8a", color="#3b82f6", label="Accuracy")
        ax.bar(
            centers,
            [abs(c - a) if cnt > 0 else 0.0 for a, c, cnt in zip(accs, confs, counts)],
            bottom=[min(a, c) for a, c in zip(accs, confs)],
            width=0.09,
            alpha=0.35,
            color="#ef4444",
            edgecolor="#b91c1c",
            hatch="//",
            label="Calibration Gap",
        )
        ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8.5)

    axes[0].set_ylabel("Accuracy")
    plt.suptitle("ConvNeXt-Tiny Recipe (Seed-Averaged) Reliability Diagram", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_val_curves(
    curves_data: list[tuple[str, list[pd.DataFrame]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for label, dfs in curves_data:
        if not dfs:
            continue
        epochs = dfs[0]["epoch"].to_numpy()
        f1_mat = np.stack([d["val_macro_f1"].to_numpy() for d in dfs], axis=0)
        loss_mat = np.stack([d["train_loss"].to_numpy() for d in dfs], axis=0)

        f1_mean = f1_mat.mean(axis=0)
        f1_std = f1_mat.std(axis=0, ddof=1) if f1_mat.shape[0] > 1 else np.zeros_like(f1_mean)
        loss_mean = loss_mat.mean(axis=0)
        loss_std = loss_mat.std(axis=0, ddof=1) if loss_mat.shape[0] > 1 else np.zeros_like(loss_mean)

        axes[0].plot(epochs, f1_mean, marker="o", ms=3, lw=2, label=label)
        axes[0].fill_between(epochs, f1_mean - f1_std, f1_mean + f1_std, alpha=0.18)

        axes[1].plot(epochs, loss_mean, marker="o", ms=3, lw=2, label=label)
        axes[1].fill_between(epochs, loss_mean - loss_std, loss_mean + loss_std, alpha=0.18)

    axes[0].set_title("Validation Macro-F1 per Epoch (Mean ± Std)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Macro-F1")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Training Loss per Epoch (Mean ± Std)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Training Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_bars(
    ablation_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    labels = [r["display_name"] for r in ablation_rows]
    acc_means = [r["accuracy_mean"] for r in ablation_rows]
    acc_stds = [r["accuracy_std"] or 0.0 for r in ablation_rows]
    f1_means = [r["macro_f1_mean"] for r in ablation_rows]
    f1_stds = [r["macro_f1_std"] or 0.0 for r in ablation_rows]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5))
    b1 = ax.bar(x - width / 2, acc_means, width, yerr=acc_stds, capsize=4, label="Accuracy", color="#2563eb")
    b2 = ax.bar(x + width / 2, f1_means, width, yerr=f1_stds, capsize=4, label="Macro-F1", color="#059669")

    for bars, stds in [(b1, acc_stds), (b2, f1_stds)]:
        for bar, s in zip(bars, stds):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + s + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.5, 1.06)
    ax.set_ylabel("Score (Mean ± Std across 3 seeds)")
    ax.set_title("ConvNeXt-Tiny Matched-Schedule Ablation & Schedule Comparison", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
