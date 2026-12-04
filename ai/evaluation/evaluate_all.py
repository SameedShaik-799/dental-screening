"""Phase 4: Comprehensive evaluation, calibration, plots, deployment export, and results summary."""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ai.dataset.constants import CANONICAL_CLASSES
from ai.evaluation.metrics import (
    compute_ece,
    evaluate_predictions,
    fit_temperature,
    softmax_np,
)
from ai.evaluation.plots import (
    plot_ablation_bars,
    plot_confusion_matrices,
    plot_leak_bin_accuracy,
    plot_per_class_f1,
    plot_pipeline_overview,
    plot_reliability_diagram,
    plot_roc_curves,
    plot_val_curves,
)
from ai.training.run_all_experiments import EXPERIMENTS
from ai.utils.repro import collect_environment_info

DISPLAY_NAMES: dict[str, str] = {
    "resnet50": "ResNet50 (12ep, 3e-4)",
    "efficientnet_b2": "EfficientNet-B2 (12ep, 3e-4)",
    "convnext_tiny_plain_12ep": "ConvNeXt-Tiny Plain (12ep, 3e-4)",
    "convnext_tiny_recipe": "ConvNeXt-Tiny Recipe (15ep, 2e-4)",
    "ablation_plain_15ep": "Plain (15ep, 2e-4)",
    "ablation_ema_only": "+EMA Only (15ep, 2e-4)",
    "ablation_cutmix_only": "+CutMix Only (15ep, 2e-4)",
    "ablation_droppath_only": "+StochDepth Only (15ep, 2e-4)",
}

PAPER_REFERENCE: dict[str, dict[str, Any]] = {
    "resnet50": {"acc": 0.932, "macro_f1": 0.854},
    "efficientnet_b2": {"acc": 0.929, "macro_f1": 0.862},
    "convnext_tiny_plain_12ep": {
        "acc_mean": 0.936,
        "acc_std": 0.015,
        "macro_f1_mean": 0.866,
        "macro_f1_std": 0.037,
        "leak_bins": {"low": 0.916, "mid": 0.932, "high": 0.948},
        "ece": 0.093,
    },
    "convnext_tiny_recipe": {
        "acc_mean": 0.958,
        "acc_std": 0.003,
        "macro_f1_mean": 0.912,
        "macro_f1_std": 0.006,
        "leak_bins": {"low": 0.945, "mid": 0.959, "high": 0.962},
        "ece": 0.081,
    },
}


def _mean_std(vals: list[float]) -> tuple[float, float | None]:
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
    return round(mean, 6), (round(std, 6) if std is not None else None)


def evaluate_experiment_group(
    run_name: str,
    seeds: tuple[int, ...],
    checkpoints_dir: Path,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    val_labels = val_df["class_idx"].to_numpy(dtype=int)
    test_labels = test_df["class_idx"].to_numpy(dtype=int)

    per_seed_results: dict[str, Any] = {}
    val_probs_list: list[np.ndarray] = []
    test_probs_list: list[np.ndarray] = []
    val_logits_list: list[np.ndarray] = []
    test_logits_list: list[np.ndarray] = []
    histories: list[pd.DataFrame] = []

    best_seed = None
    best_seed_val_f1 = -1.0

    for seed in seeds:
        sdir = checkpoints_dir / run_name / f"seed_{seed}"
        if not (sdir / "test_probs.npy").exists():
            raise FileNotFoundError(f"Missing evaluation files in {sdir}")
        summary = json.loads((sdir / "run_summary.json").read_text(encoding="utf-8"))
        v_probs = np.load(sdir / "val_probs.npy")
        t_probs = np.load(sdir / "test_probs.npy")
        v_logits = np.load(sdir / "val_logits.npy")
        t_logits = np.load(sdir / "test_logits.npy")
        hist = pd.read_csv(sdir / "history.csv")

        val_probs_list.append(v_probs)
        test_probs_list.append(t_probs)
        val_logits_list.append(v_logits)
        test_logits_list.append(t_logits)
        histories.append(hist)

        seed_eval = evaluate_predictions(t_probs, test_df, CANONICAL_CLASSES)
        # Single-seed validation-fit temperature scaling
        temp_s = fit_temperature(v_logits, val_labels)
        t_probs_cal = softmax_np(t_logits / temp_s)
        ece_cal_s, _ = compute_ece(t_probs_cal, test_labels, n_bins=10)
        seed_eval["temperature_val_fit"] = round(temp_s, 6)
        seed_eval["ece_after_temp_scaling"] = round(ece_cal_s, 6)
        seed_eval["best_epoch"] = summary["best_epoch"]
        seed_eval["val_macro_f1"] = summary["val_macro_f1"]
        seed_eval["val_acc"] = summary["val_acc"]
        per_seed_results[str(seed)] = seed_eval

        if summary["val_macro_f1"] > best_seed_val_f1:
            best_seed_val_f1 = summary["val_macro_f1"]
            best_seed = seed

    # Aggregate across seeds (mean ± sample std)
    accs = [per_seed_results[str(s)]["accuracy"] for s in seeds]
    f1s = [per_seed_results[str(s)]["macro_f1"] for s in seeds]
    eces = [per_seed_results[str(s)]["ece"] for s in seeds]

    acc_mean, acc_std = _mean_std(accs)
    f1_mean, f1_std = _mean_std(f1s)
    ece_mean, ece_std = _mean_std(eces)

    # Pooled confusion matrix across seeds
    cm_pooled_raw = np.sum(
        [np.array(per_seed_results[str(s)]["confusion_matrix_raw"], dtype=np.int64) for s in seeds],
        axis=0,
    )
    row_sums = cm_pooled_raw.sum(axis=1, keepdims=True)
    cm_pooled_norm = np.divide(
        cm_pooled_raw.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm_pooled_raw, dtype=np.float64),
        where=row_sums > 0,
    )

    # Seed-averaged probabilities (ensemble over seeds) & validation-fit temperature scaling
    seed_avg_val_probs = np.mean(val_probs_list, axis=0)
    seed_avg_test_probs = np.mean(test_probs_list, axis=0)
    seed_avg_eval = evaluate_predictions(seed_avg_test_probs, test_df, CANONICAL_CLASSES)

    # Log-prob pseudo-logits of seed-averaged probabilities for temperature scaling
    seed_avg_val_logp = np.log(np.clip(seed_avg_val_probs, 1e-12, 1.0))
    seed_avg_test_logp = np.log(np.clip(seed_avg_test_probs, 1e-12, 1.0))
    temp_ens = fit_temperature(seed_avg_val_logp, val_labels)
    seed_avg_test_probs_cal = softmax_np(seed_avg_test_logp / temp_ens)
    ece_before_ens, bins_before_ens = compute_ece(seed_avg_test_probs, test_labels, n_bins=10)
    ece_after_ens, bins_after_ens = compute_ece(seed_avg_test_probs_cal, test_labels, n_bins=10)

    # Per-class mean ± std across seeds
    per_class_agg: dict[str, dict[str, Any]] = {}
    for cls in CANONICAL_CLASSES:
        c_f1s = [per_seed_results[str(s)]["per_class"][cls]["f1"] for s in seeds]
        c_precs = [per_seed_results[str(s)]["per_class"][cls]["precision"] for s in seeds]
        c_recs = [per_seed_results[str(s)]["per_class"][cls]["recall"] for s in seeds]
        c_aucs = [
            per_seed_results[str(s)]["per_class"][cls]["ovr_roc_auc"]
            for s in seeds
            if per_seed_results[str(s)]["per_class"][cls]["ovr_roc_auc"] is not None
        ]
        f1_m, f1_sd = _mean_std(c_f1s)
        p_m, _ = _mean_std(c_precs)
        r_m, _ = _mean_std(c_recs)
        auc_m, _ = _mean_std(c_aucs) if c_aucs else (None, None)
        per_class_agg[cls] = {
            "precision_mean": p_m,
            "recall_mean": r_m,
            "f1_mean": f1_m,
            "f1_std": f1_sd,
            "ovr_roc_auc_mean": auc_m,
            "support": per_seed_results[str(seeds[0])]["per_class"][cls]["support"],
            "low_support_flag": per_seed_results[str(seeds[0])]["per_class"][cls]["low_support_flag"],
        }

    # Leak-bin mean ± std across seeds
    leak_bin_agg: dict[str, dict[str, Any]] = {}
    for b_name in ["low", "mid", "high"]:
        b_accs = [per_seed_results[str(s)]["leak_bin_metrics"][b_name]["accuracy"] for s in seeds]
        b_f1s = [per_seed_results[str(s)]["leak_bin_metrics"][b_name]["macro_f1"] for s in seeds]
        bm_acc, bsd_acc = _mean_std(b_accs)
        bm_f1, bsd_f1 = _mean_std(b_f1s)
        leak_bin_agg[b_name] = {
            "count": per_seed_results[str(seeds[0])]["leak_bin_metrics"][b_name]["count"],
            "accuracy_mean": bm_acc,
            "accuracy_std": bsd_acc,
            "macro_f1_mean": bm_f1,
            "macro_f1_std": bsd_f1,
        }

    return {
        "run_name": run_name,
        "display_name": DISPLAY_NAMES.get(run_name, run_name),
        "seeds": list(seeds),
        "best_seed_by_val_macro_f1": best_seed,
        "accuracy_mean": acc_mean,
        "accuracy_std": acc_std,
        "macro_f1_mean": f1_mean,
        "macro_f1_std": f1_std,
        "ece_single_seed_mean": ece_mean,
        "ece_single_seed_std": ece_std,
        "pooled_confusion_matrix_raw": cm_pooled_raw.tolist(),
        "pooled_confusion_matrix_row_norm": np.round(cm_pooled_norm, 6).tolist(),
        "per_class_summary": per_class_agg,
        "leak_bin_summary": leak_bin_agg,
        "seed_averaged_ensemble": {
            "accuracy": seed_avg_eval["accuracy"],
            "macro_f1": seed_avg_eval["macro_f1"],
            "bootstrap_95_ci": seed_avg_eval["bootstrap_95_ci"],
            "per_class": seed_avg_eval["per_class"],
            "leak_bin_metrics": seed_avg_eval["leak_bin_metrics"],
            "ece_before": round(ece_before_ens, 6),
            "ece_after": round(ece_after_ens, 6),
            "temperature_val_fit": round(temp_ens, 6),
            "bins_before": bins_before_ens,
            "bins_after": bins_after_ens,
        },
        "per_seed": per_seed_results,
        "_histories": histories,
        "_seed_avg_test_probs": seed_avg_test_probs,
    }


def export_deployed_artifacts(
    recipe_result: dict[str, Any],
    checkpoints_dir: Path,
    deploy_dir: Path,
    label_map_src: Path,
    model_version: str = "1.0.0",
) -> dict[str, Any]:
    best_seed = recipe_result["best_seed_by_val_macro_f1"]
    src_ckpt = checkpoints_dir / "convnext_tiny_recipe" / f"seed_{best_seed}" / "best.pt"
    if not src_ckpt.exists():
        raise FileNotFoundError(f"Best recipe checkpoint missing: {src_ckpt}")

    deploy_dir.mkdir(parents=True, exist_ok=True)
    dst_ckpt = deploy_dir / "convnext_recipe.pt"
    shutil.copy2(src_ckpt, dst_ckpt)

    dst_label_map = deploy_dir / "label_map.json"
    shutil.copy2(label_map_src, dst_label_map)

    seed_info = recipe_result["per_seed"][str(best_seed)]
    temp_val = float(seed_info["temperature_val_fit"])

    temp_payload = {
        "temperature": temp_val,
        "fitted_on": "validation_split_only",
        "selected_seed": best_seed,
        "ece_before": seed_info["ece"],
        "ece_after": seed_info["ece_after_temp_scaling"],
        "seed_avg_temperature": recipe_result["seed_averaged_ensemble"]["temperature_val_fit"],
        "seed_avg_ece_before": recipe_result["seed_averaged_ensemble"]["ece_before"],
        "seed_avg_ece_after": recipe_result["seed_averaged_ensemble"]["ece_after"],
    }
    (deploy_dir / "temperature.json").write_text(json.dumps(temp_payload, indent=2), encoding="utf-8")

    training_config = {
        "model_name": "ConvNeXt-Tiny-Recipe",
        "arch": "convnext_tiny",
        "model_version": model_version,
        "num_classes": 6,
        "image_size": 224,
        "imagenet_mean": [0.485, 0.456, 0.406],
        "imagenet_std": [0.229, 0.224, 0.225],
        "drop_path_rate": 0.1,
        "cutmix_prob": 0.5,
        "use_ema": True,
        "ema_decay": 0.998,
        "epochs": 15,
        "peak_lr": 2e-4,
        "selected_seed": best_seed,
        "best_epoch": seed_info["best_epoch"],
        "temperature": temp_val,
        "confidence_threshold": 0.60,
        "classes": CANONICAL_CLASSES,
    }
    (deploy_dir / "training_config.json").write_text(json.dumps(training_config, indent=2), encoding="utf-8")
    (deploy_dir / "model_version.txt").write_text(f"{model_version}\n", encoding="utf-8")
    print(f"Exported deployed artifacts (seed={best_seed}, T={temp_val:.4f}) to {deploy_dir}")
    return training_config


def write_results_summary_md(
    results: dict[str, Any],
    out_md: Path,
) -> None:
    lines: list[str] = []
    lines.append("# Experimental Results Summary (Actual Run vs Paper Reference)\n")
    lines.append(
        "> **Disclaimer:** All numbers in the *Actual* columns come directly from executing the Phase 1–4 "
        "pipeline on this workspace's dataset splits (`results.json`). Paper values are shown strictly for comparison.\n"
    )
    lines.append("## 1. Model Comparison (Test Set, n = 1,449)\n")
    lines.append("| Model | Seeds | Actual Accuracy | Actual Macro-F1 | Actual ECE (Single / Ens->Temp) | Paper Reference (Acc / F1) |")
    lines.append("|---|---:|---|---|---|---|")

    for name in ["resnet50", "efficientnet_b2", "convnext_tiny_plain_12ep", "convnext_tiny_recipe"]:
        m = results["models"][name]
        acc_str = f"{m['accuracy_mean']:.4f}" + (f" ± {m['accuracy_std']:.4f}" if m["accuracy_std"] is not None else "")
        f1_str = f"{m['macro_f1_mean']:.4f}" + (f" ± {m['macro_f1_std']:.4f}" if m["macro_f1_std"] is not None else "")
        ens = m["seed_averaged_ensemble"]
        ece_str = f"{m['ece_single_seed_mean']:.4f} / {ens['ece_before']:.4f} → {ens['ece_after']:.4f}"
        pref = PAPER_REFERENCE.get(name, {})
        if "acc" in pref:
            p_str = f"{pref['acc']:.3f} / {pref['macro_f1']:.3f}"
        elif "acc_mean" in pref:
            p_str = f"{pref['acc_mean']:.3f}±{pref['acc_std']:.3f} / {pref['macro_f1_mean']:.3f}±{pref['macro_f1_std']:.3f}"
        else:
            p_str = "—"
        lines.append(f"| {m['display_name']} | {len(m['seeds'])} | {acc_str} | {f1_str} | {ece_str} | {p_str} |")

    lines.append("\n## 2. Matched-Schedule Ablation (ConvNeXt-Tiny, 15 epochs, LR 2e-4, Seeds 0,1,2) & Schedule Effect\n")
    lines.append("| Variant | Schedule | Accuracy (Mean ± Std) | Macro-F1 (Mean ± Std) | Seed-Avg ECE (Before → After T) |")
    lines.append("|---|---|---|---|---|")
    for name in [
        "convnext_tiny_plain_12ep",
        "ablation_plain_15ep",
        "ablation_ema_only",
        "ablation_cutmix_only",
        "ablation_droppath_only",
        "convnext_tiny_recipe",
    ]:
        m = results["models"][name]
        sched = "12 ep, 3e-4" if name == "convnext_tiny_plain_12ep" else "15 ep, 2e-4"
        acc_str = f"{m['accuracy_mean']:.4f} ± {m['accuracy_std']:.4f}"
        f1_str = f"{m['macro_f1_mean']:.4f} ± {m['macro_f1_std']:.4f}"
        ens = m["seed_averaged_ensemble"]
        lines.append(f"| {m['display_name']} | {sched} | {acc_str} | {f1_str} | {ens['ece_before']:.4f} → {ens['ece_after']:.4f} (T={ens['temperature_val_fit']:.3f}) |")

    lines.append("\n## 3. Leak-Stratified Test Accuracy\n")
    lines.append("| Model | Low (<0.85) | Mid (0.85–0.90) | High (>=0.90) |")
    lines.append("|---|---|---|---|")
    for name in ["resnet50", "efficientnet_b2", "convnext_tiny_plain_12ep", "convnext_tiny_recipe"]:
        m = results["models"][name]
        lb = m["leak_bin_summary"]
        lines.append(
            f"| {m['display_name']} | {lb['low']['accuracy_mean']:.4f} (n={lb['low']['count']}) | "
            f"{lb['mid']['accuracy_mean']:.4f} (n={lb['mid']['count']}) | "
            f"{lb['high']['accuracy_mean']:.4f} (n={lb['high']['count']}) |"
        )

    lines.append("\n## 4. Per-Class Test Metrics (ConvNeXt-Tiny Recipe, Seed-Averaged)\n")
    lines.append("| Class | Support | Precision | Recall | F1 | OvR ROC AUC | Note |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    rec_ens = results["models"]["convnext_tiny_recipe"]["seed_averaged_ensemble"]
    for cls in CANONICAL_CLASSES:
        pc = rec_ens["per_class"][cls]
        flag = "Low test support*" if pc["low_support_flag"] else ""
        auc_s = f"{pc['ovr_roc_auc']:.4f}" if pc["ovr_roc_auc"] is not None else "—"
        lines.append(
            f"| {cls}{'*' if pc['low_support_flag'] else ''} | {pc['support']} | {pc['precision']:.4f} | "
            f"{pc['recall']:.4f} | {pc['f1']:.4f} | {auc_s} | {flag} |"
        )

    lines.append("\n## 5. Group-Resampled 95% Bootstrap Confidence Intervals (2,000 resamples)\n")
    for name in ["convnext_tiny_plain_12ep", "convnext_tiny_recipe"]:
        ens = results["models"][name]["seed_averaged_ensemble"]
        ci = ens["bootstrap_95_ci"]
        lines.append(
            f"- **{results['models'][name]['display_name']} (Seed-Averaged):** "
            f"Accuracy `{ens['accuracy']:.4f}` (95% CI: `[{ci['accuracy']['ci95_low']:.4f}, {ci['accuracy']['ci95_high']:.4f}]`), "
            f"Macro-F1 `{ens['macro_f1']:.4f}` (95% CI: `[{ci['macro_f1']['ci95_low']:.4f}, {ci['macro_f1']['ci95_high']:.4f}]`)"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md}")


def evaluate_all(
    splits_dir: Path = Path("ai/splits"),
    checkpoints_dir: Path = Path("ai/checkpoints"),
    eval_dir: Path = Path("ai/evaluation"),
    deploy_dir: Path = Path("ai/checkpoints/deployed"),
    label_map_path: Path = Path("ai/dataset/label_map.json"),
    docs_dir: Path = Path("docs"),
) -> dict[str, Any]:
    val_df = pd.read_csv(splits_dir / "val.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")
    audit_summary = json.loads((eval_dir / "audit_summary.json").read_text(encoding="utf-8"))
    split_summary = json.loads((splits_dir / "split_summary.json").read_text(encoding="utf-8"))

    models_out: dict[str, Any] = {}
    histories_map: dict[str, list[pd.DataFrame]] = {}
    seed_avg_probs_map: dict[str, np.ndarray] = {}

    for spec in EXPERIMENTS:
        res = evaluate_experiment_group(
            run_name=spec.run_name,
            seeds=spec.seeds,
            checkpoints_dir=checkpoints_dir,
            val_df=val_df,
            test_df=test_df,
        )
        histories_map[spec.run_name] = res.pop("_histories")
        seed_avg_probs_map[spec.run_name] = res.pop("_seed_avg_test_probs")
        res["experiment_group"] = spec.group
        res["epochs"] = spec.epochs
        res["peak_lr"] = spec.peak_lr
        models_out[spec.run_name] = res

    eval_dir.mkdir(parents=True, exist_ok=True)
    deployed_cfg = export_deployed_artifacts(
        recipe_result=models_out["convnext_tiny_recipe"],
        checkpoints_dir=checkpoints_dir,
        deploy_dir=deploy_dir,
        label_map_src=label_map_path,
        model_version="1.0.0",
    )

    # Save CSV tables
    comp_rows = []
    leak_rows = []
    cal_rows = []
    per_class_rows = []
    for spec in EXPERIMENTS:
        m = models_out[spec.run_name]
        ens = m["seed_averaged_ensemble"]
        comp_rows.append(
            {
                "run_name": spec.run_name,
                "display_name": m["display_name"],
                "group": spec.group,
                "epochs": spec.epochs,
                "peak_lr": spec.peak_lr,
                "n_seeds": len(spec.seeds),
                "accuracy_mean": m["accuracy_mean"],
                "accuracy_std": m["accuracy_std"],
                "macro_f1_mean": m["macro_f1_mean"],
                "macro_f1_std": m["macro_f1_std"],
                "seed_avg_accuracy": ens["accuracy"],
                "seed_avg_macro_f1": ens["macro_f1"],
                "ece_single_mean": m["ece_single_seed_mean"],
                "ece_seed_avg_before": ens["ece_before"],
                "ece_seed_avg_after": ens["ece_after"],
                "temp_seed_avg": ens["temperature_val_fit"],
            }
        )
        for b_name in ["low", "mid", "high"]:
            lb = m["leak_bin_summary"][b_name]
            leak_rows.append(
                {
                    "run_name": spec.run_name,
                    "display_name": m["display_name"],
                    "leak_bin": b_name,
                    "count": lb["count"],
                    "accuracy_mean": lb["accuracy_mean"],
                    "accuracy_std": lb["accuracy_std"],
                    "macro_f1_mean": lb["macro_f1_mean"],
                    "macro_f1_std": lb["macro_f1_std"],
                }
            )
        cal_rows.append(
            {
                "run_name": spec.run_name,
                "display_name": m["display_name"],
                "ece_single_seed_mean": m["ece_single_seed_mean"],
                "ece_seed_avg_before": ens["ece_before"],
                "ece_seed_avg_after": ens["ece_after"],
                "temperature_val_fit": ens["temperature_val_fit"],
            }
        )
        for cls in CANONICAL_CLASSES:
            pc = m["per_class_summary"][cls]
            per_class_rows.append(
                {
                    "run_name": spec.run_name,
                    "display_name": m["display_name"],
                    "class_name": cls,
                    "support": pc["support"],
                    "low_support_flag": pc["low_support_flag"],
                    "precision_mean": pc["precision_mean"],
                    "recall_mean": pc["recall_mean"],
                    "f1_mean": pc["f1_mean"],
                    "f1_std": pc["f1_std"],
                    "ovr_roc_auc_mean": pc["ovr_roc_auc_mean"],
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(eval_dir / "model_comparison.csv", index=False)
    comp_df[comp_df["run_name"].isin([
        "convnext_tiny_plain_12ep",
        "ablation_plain_15ep",
        "ablation_ema_only",
        "ablation_cutmix_only",
        "ablation_droppath_only",
        "convnext_tiny_recipe",
    ])].to_csv(eval_dir / "ablation_comparison.csv", index=False)
    pd.DataFrame(leak_rows).to_csv(eval_dir / "leak_bin_metrics.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(eval_dir / "calibration.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(eval_dir / "per_class_metrics.csv", index=False)

    # Generate all required plots
    plot_pipeline_overview(audit_summary, split_summary, eval_dir / "pipeline_overview.png")
    main_names = ["resnet50", "efficientnet_b2", "convnext_tiny_plain_12ep", "convnext_tiny_recipe"]
    plot_confusion_matrices(
        [(models_out[n]["display_name"], np.array(models_out[n]["pooled_confusion_matrix_row_norm"])) for n in main_names],
        CANONICAL_CLASSES,
        eval_dir / "confusion_matrices.png",
    )
    plot_per_class_f1(
        [(models_out[n]["display_name"], models_out[n]["seed_averaged_ensemble"]) for n in main_names],
        CANONICAL_CLASSES,
        eval_dir / "per_class_f1.png",
    )
    plot_leak_bin_accuracy(
        [(models_out[n]["display_name"], models_out[n]["seed_averaged_ensemble"]) for n in main_names],
        eval_dir / "leak_bin_accuracy.png",
    )
    plot_roc_curves(
        seed_avg_probs_map["convnext_tiny_recipe"],
        test_df["class_idx"].to_numpy(dtype=int),
        CANONICAL_CLASSES,
        "ConvNeXt-Tiny Recipe (Seed-Averaged) One-vs-Rest ROC Curves",
        eval_dir / "roc_curves.png",
    )
    rec_ens = models_out["convnext_tiny_recipe"]["seed_averaged_ensemble"]
    plot_reliability_diagram(
        rec_ens["bins_before"],
        rec_ens["ece_before"],
        rec_ens["bins_after"],
        rec_ens["ece_after"],
        rec_ens["temperature_val_fit"],
        eval_dir / "reliability_diagram.png",
    )
    plot_val_curves(
        [
            (models_out[n]["display_name"], histories_map[n])
            for n in ["convnext_tiny_plain_12ep", "ablation_plain_15ep", "convnext_tiny_recipe"]
        ],
        eval_dir / "val_curves.png",
    )
    ablation_order = [
        "convnext_tiny_plain_12ep",
        "ablation_plain_15ep",
        "ablation_ema_only",
        "ablation_cutmix_only",
        "ablation_droppath_only",
        "convnext_tiny_recipe",
    ]
    plot_ablation_bars([models_out[n] for n in ablation_order], eval_dir / "ablation_comparison.png")

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": collect_environment_info(),
        "dataset_audit": audit_summary,
        "split_summary": split_summary,
        "deployed_model": deployed_cfg,
        "paper_reference": PAPER_REFERENCE,
        "models": models_out,
    }
    results_path = eval_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved comprehensive results to {results_path}")

    write_results_summary_md(results, docs_dir / "results_summary.md")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all Phase 3 trained models and generate Phase 4 outputs.")
    parser.add_argument("--splits-dir", type=Path, default=Path("ai/splits"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("ai/checkpoints"))
    parser.add_argument("--eval-dir", type=Path, default=Path("ai/evaluation"))
    parser.add_argument("--deploy-dir", type=Path, default=Path("ai/checkpoints/deployed"))
    parser.add_argument("--label-map", type=Path, default=Path("ai/dataset/label_map.json"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    args = parser.parse_args()
    evaluate_all(
        splits_dir=args.splits_dir,
        checkpoints_dir=args.checkpoints_dir,
        eval_dir=args.eval_dir,
        deploy_dir=args.deploy_dir,
        label_map_path=args.label_map,
        docs_dir=args.docs_dir,
    )


if __name__ == "__main__":
    main()
