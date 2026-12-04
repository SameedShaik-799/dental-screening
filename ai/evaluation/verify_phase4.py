"""Phase 4 verification script: verify results.json, CSVs, plots, and deployed artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from ai.training.run_all_experiments import EXPERIMENTS


def verify_phase4(
    eval_dir: Path = Path("ai/evaluation"),
    deploy_dir: Path = Path("ai/checkpoints/deployed"),
    docs_dir: Path = Path("docs"),
) -> None:
    required_eval_files = [
        "results.json",
        "model_comparison.csv",
        "ablation_comparison.csv",
        "per_class_metrics.csv",
        "leak_bin_metrics.csv",
        "calibration.csv",
        "pipeline_overview.png",
        "confusion_matrices.png",
        "per_class_f1.png",
        "leak_bin_accuracy.png",
        "roc_curves.png",
        "reliability_diagram.png",
        "val_curves.png",
        "ablation_comparison.png",
    ]
    for fname in required_eval_files:
        p = eval_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty Phase 4 file: {p}"

    required_deploy_files = [
        "convnext_recipe.pt",
        "label_map.json",
        "training_config.json",
        "temperature.json",
        "model_version.txt",
    ]
    for fname in required_deploy_files:
        p = deploy_dir / fname
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty deployed artifact: {p}"

    assert (docs_dir / "results_summary.md").exists(), "Missing docs/results_summary.md"

    results = json.loads((eval_dir / "results.json").read_text(encoding="utf-8"))
    for spec in EXPERIMENTS:
        assert spec.run_name in results["models"], f"Missing model in results.json: {spec.run_name}"
        m = results["models"][spec.run_name]
        assert len(m["per_seed"]) == len(spec.seeds), f"Seed count mismatch for {spec.run_name}"

    print("[PASS] All Phase 4 evaluation tables, plots, results.json, docs/results_summary.md, and deployed artifacts verified.")


if __name__ == "__main__":
    verify_phase4()
