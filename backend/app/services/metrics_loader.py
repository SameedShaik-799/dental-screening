"""Load audit, split, and evaluation artifacts. Never invent metric values."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config.settings import Settings, resolve_backend_path


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def protocol_summary(settings: Settings) -> dict[str, Any]:
    audit = _read_json(resolve_backend_path(settings.audit_summary_path)) or {}
    split = _read_json(resolve_backend_path(settings.split_summary_path)) or {}
    resolution = _read_json(resolve_backend_path(settings.resolution_shortcut_path)) or {}
    md5 = audit.get("md5_audit", {})
    phash = audit.get("phash_audit_raw", {})
    clustering = split.get("clustering", {})
    return {
        "source": "workspace audit and split files",
        "raw_images": md5.get("total_raw_images"),
        "unique_md5_hashes": md5.get("unique_md5_hashes"),
        "exact_redundant_copies": md5.get("total_redundant_copies_beyond_unique"),
        "remaining_after_md5": md5.get("remaining_after_md5_dedup"),
        "near_duplicate_images": phash.get("images_with_near_duplicate"),
        "near_duplicate_pairs": phash.get("total_near_duplicate_pairs"),
        "cross_class_near_duplicate_pairs": phash.get("cross_class_near_duplicate_pairs"),
        "class_counts_raw": audit.get("raw_class_counts"),
        "total_groups": clustering.get("total_groups"),
        "largest_group_size": clustering.get("largest_group_size"),
        "subset_class_counts": split.get("subset_class_counts"),
        "leak_bin_counts": split.get("leak_bin_counts"),
        "test_any_train_sim_ge_095_share": split.get("test_any_train_sim_ge_095_share"),
        "test_same_train_sim_ge_090_share": split.get("test_same_train_sim_ge_090_share"),
        "test_same_train_sim_ge_092_share": split.get("test_same_train_sim_ge_092_share"),
        "resolution_shortcut": {
            "decision_tree_cv_accuracy_mean": resolution.get("decision_tree_cv_accuracy_mean"),
            "majority_baseline_cv_accuracy_mean": resolution.get("majority_baseline_cv_accuracy_mean"),
            "note": resolution.get("note"),
        },
    }


def load_results_file(settings: Settings) -> dict[str, Any] | None:
    return _read_json(resolve_backend_path(settings.evaluation_results_path))


def metrics_documents_from_results(results: dict[str, Any]) -> list[dict[str, Any]]:
    """Map results.json into model_metrics documents. Values are copied, not invented."""
    docs: list[dict[str, Any]] = []
    generated = results.get("generated_at")
    version = (results.get("deployed_model") or {}).get("model_version", "1.0.0")
    for run_name, model in (results.get("models") or {}).items():
        ensemble = model.get("seed_averaged_ensemble") or {}
        per_class = model.get("per_class_summary") or ensemble.get("per_class") or {}
        per_class_f1 = {
            name: (stats.get("f1_mean") if "f1_mean" in stats else stats.get("f1"))
            for name, stats in per_class.items()
            if isinstance(stats, dict)
        }
        leak = {}
        for bin_name, stats in (model.get("leak_bin_summary") or {}).items():
            if isinstance(stats, dict):
                leak[bin_name] = stats.get("accuracy_mean")
        docs.append(
            {
                "model_name": model.get("display_name", run_name),
                "run_name": run_name,
                "model_version": version,
                "evaluation_mode": "group_aware_test_split",
                "accuracy": model.get("accuracy_mean"),
                "macro_f1": model.get("macro_f1_mean"),
                "accuracy_std": model.get("accuracy_std"),
                "macro_f1_std": model.get("macro_f1_std"),
                "per_class_f1": per_class_f1,
                "leak_bin_accuracy": leak,
                "ece": ensemble.get("ece_before", model.get("ece_single_seed_mean")),
                "ece_after_temperature": ensemble.get("ece_after"),
                "seeds": model.get("seeds"),
                "evaluation_date": generated,
            }
        )
    return docs
