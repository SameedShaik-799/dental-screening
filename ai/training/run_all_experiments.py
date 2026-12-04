"""Orchestrate all baseline, proposed recipe, and matched-schedule ablation training runs."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ai.training.dataset import load_preloaded_splits
from ai.training.train_model import train_single_run


@dataclass(frozen=True)
class ExperimentSpec:
    run_name: str
    arch: str
    epochs: int
    peak_lr: float
    drop_path_rate: float
    cutmix_prob: float
    use_ema: bool
    ema_decay: float
    seeds: tuple[int, ...]
    group: str


EXPERIMENTS: list[ExperimentSpec] = [
    # Baselines (12 epochs, LR 3e-4)
    ExperimentSpec("resnet50", "resnet50", 12, 3e-4, 0.0, 0.0, False, 0.998, (0,), "baseline"),
    ExperimentSpec("efficientnet_b2", "efficientnet_b2", 12, 3e-4, 0.0, 0.0, False, 0.998, (0,), "baseline"),
    ExperimentSpec("convnext_tiny_plain_12ep", "convnext_tiny", 12, 3e-4, 0.0, 0.0, False, 0.998, (0, 1, 2), "baseline"),
    # Proposed Recipe (15 epochs, LR 2e-4)
    ExperimentSpec("convnext_tiny_recipe", "convnext_tiny", 15, 2e-4, 0.1, 0.5, True, 0.998, (0, 1, 2), "recipe"),
    # Matched-Schedule Ablation (15 epochs, LR 2e-4)
    ExperimentSpec("ablation_plain_15ep", "convnext_tiny", 15, 2e-4, 0.0, 0.0, False, 0.998, (0, 1, 2), "ablation"),
    ExperimentSpec("ablation_ema_only", "convnext_tiny", 15, 2e-4, 0.0, 0.0, True, 0.998, (0, 1, 2), "ablation"),
    ExperimentSpec("ablation_cutmix_only", "convnext_tiny", 15, 2e-4, 0.0, 0.5, False, 0.998, (0, 1, 2), "ablation"),
    ExperimentSpec("ablation_droppath_only", "convnext_tiny", 15, 2e-4, 0.1, 0.0, False, 0.998, (0, 1, 2), "ablation"),
]


def run_all(
    micro_batch_size: int = 32,
    effective_batch_size: int = 64,
    num_workers: int = 0,
    splits_dir: Path = Path("ai/splits"),
    output_dir: Path = Path("ai/checkpoints"),
    only_names: set[str] | None = None,
    overwrite: bool = False,
) -> None:
    bundle = None
    manifest_rows = []
    for spec in EXPERIMENTS:
        if only_names and spec.run_name not in only_names:
            continue
        for seed in spec.seeds:
            run_dir = output_dir / spec.run_name / f"seed_{seed}"
            summary_file = run_dir / "run_summary.json"
            if (
                not overwrite
                and summary_file.exists()
                and (run_dir / "best.pt").exists()
                and (run_dir / "test_logits.npy").exists()
            ):
                print(f"[SKIP] Already completed: {spec.run_name} seed={seed}", flush=True)
                summary = json.loads(summary_file.read_text(encoding="utf-8"))
            else:
                if bundle is None:
                    print("Preloading 256x256 dataset splits into RAM once...", flush=True)
                    bundle = load_preloaded_splits(splits_dir, size=256)
                summary = train_single_run(
                    run_name=spec.run_name,
                    arch=spec.arch,
                    seed=seed,
                    epochs=spec.epochs,
                    peak_lr=spec.peak_lr,
                    drop_path_rate=spec.drop_path_rate,
                    cutmix_prob=spec.cutmix_prob,
                    use_ema=spec.use_ema,
                    ema_decay=spec.ema_decay,
                    effective_batch_size=effective_batch_size,
                    micro_batch_size=micro_batch_size,
                    num_workers=num_workers,
                    splits_dir=splits_dir,
                    output_dir=output_dir,
                    preloaded_bundle=bundle,
                )
            summary["experiment_group"] = spec.group
            manifest_rows.append(summary)

    manifest_path = output_dir / "experiments_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(
            {"specs": [asdict(s) for s in EXPERIMENTS], "runs": manifest_rows},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nAll requested experiments finished. Manifest saved to {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all Phase 3 experiments.")
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--effective-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--splits-dir", type=Path, default=Path("ai/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("ai/checkpoints"))
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of run_name values.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_all(
        micro_batch_size=args.micro_batch_size,
        effective_batch_size=args.effective_batch_size,
        num_workers=args.num_workers,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        only_names=set(args.only) if args.only else None,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
