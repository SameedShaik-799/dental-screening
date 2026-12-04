"""Single-run training script supporting baselines, ConvNeXt-Tiny recipe, and matched ablations."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from ai.models.factory import ModelEMA, create_screening_model
from ai.utils.checkpoints import load_torch_checkpoint
from ai.training.dataset import (
    PreloadedSplit,
    PreloadedSplitsBundle,
    build_gpu_eval_transform,
    build_gpu_train_transform,
    load_preloaded_splits,
)
from ai.utils.repro import set_seed


def rand_bbox(width: int, height: int, lam: float, rng: np.random.Generator) -> tuple[int, int, int, int]:
    cut_rat = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = int(width * cut_rat)
    cut_h = int(height * cut_rat)
    cx = int(rng.integers(0, width))
    cy = int(rng.integers(0, height))
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(width, cx + cut_w // 2)
    y2 = min(height, cy + cut_h // 2)
    return x1, y1, x2, y2


def apply_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    rng: np.random.Generator,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    lam = float(rng.beta(alpha, alpha))
    batch_size, _, h, w = images.shape
    perm = torch.randperm(batch_size, device=images.device)
    x1, y1, x2, y2 = rand_bbox(w, h, lam, rng)
    mixed = images.clone()
    if x2 > x1 and y2 > y1:
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(w * h)
    else:
        lam = 1.0
    return mixed, targets, targets[perm], lam


@torch.no_grad()
def predict_preloaded(
    model: nn.Module,
    split: PreloadedSplit,
    eval_tf: Any,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    n = len(split.labels)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        imgs = split.images_u8[start:end].to(device, non_blocking=True)
        imgs = eval_tf(imgs)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(imgs)
        all_logits.append(logits.float().cpu().numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = split.labels.numpy()
    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=-1).numpy()
    return logits_np, probs_np, labels_np


def train_single_run(
    run_name: str,
    arch: str,
    seed: int,
    epochs: int,
    peak_lr: float,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.1,
    drop_path_rate: float = 0.0,
    cutmix_prob: float = 0.0,
    use_ema: bool = False,
    ema_decay: float = 0.998,
    effective_batch_size: int = 64,
    micro_batch_size: int = 32,
    num_workers: int = 0,
    splits_dir: Path = Path("ai/splits"),
    output_dir: Path = Path("ai/checkpoints"),
    preloaded_bundle: PreloadedSplitsBundle | None = None,
) -> dict[str, Any]:
    if effective_batch_size % micro_batch_size != 0:
        raise ValueError("effective_batch_size must be divisible by micro_batch_size")
    grad_accum = effective_batch_size // micro_batch_size

    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    run_dir = output_dir / run_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "run_summary.json"

    bundle = preloaded_bundle if preloaded_bundle is not None else load_preloaded_splits(splits_dir, size=256)
    train_split = bundle.train
    val_split = bundle.val
    test_split = bundle.test
    class_weights = bundle.class_weights.to(device)

    train_tf = build_gpu_train_transform(224)
    eval_tf = build_gpu_eval_transform(224)

    g = torch.Generator()
    g.manual_seed(seed)
    n_train = len(train_split.labels)
    num_micro_batches = math.ceil(n_train / micro_batch_size)
    eval_bs = micro_batch_size * 2

    model = create_screening_model(
        arch=arch,
        num_classes=6,
        pretrained=True,
        drop_path_rate=drop_path_rate,
    ).to(device)

    ema_wrapper = ModelEMA(model, decay=ema_decay) if use_ema else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(num_micro_batches / grad_accum)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=peak_lr,
        total_steps=total_steps,
        pct_start=0.10,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = -1
    history_rows: list[dict[str, Any]] = []
    best_ckpt_path = run_dir / "best.pt"
    t0 = time.time()

    print(
        f"\n=== Training {run_name} | arch={arch} | seed={seed} | epochs={epochs} "
        f"| lr={peak_lr} | drop_path={drop_path_rate} | cutmix={cutmix_prob} "
        f"| ema={use_ema} ({ema_decay}) | micro_bs={micro_batch_size} accum={grad_accum} ===",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_samples = 0

        perm_idx = torch.randperm(n_train, generator=g)
        for step_idx in range(num_micro_batches):
            b_idx = perm_idx[step_idx * micro_batch_size : (step_idx + 1) * micro_batch_size]
            raw_imgs = train_split.images_u8[b_idx].to(device, non_blocking=True)
            labels = train_split.labels[b_idx].to(device, non_blocking=True)
            bs = raw_imgs.size(0)
            # Chunked GPU augmentations (4 images per random draw) for speed + diversity
            images = torch.cat([train_tf(raw_imgs[k : k + 4]) for k in range(0, bs, 4)], dim=0)

            use_cm = cutmix_prob > 0.0 and float(rng.random()) < cutmix_prob
            with torch.amp.autocast("cuda", enabled=use_amp):
                if use_cm:
                    mixed_x, y_a, y_b, lam = apply_cutmix(images, labels, rng, alpha=1.0)
                    logits = model(mixed_x)
                    loss = lam * F.cross_entropy(
                        logits, y_a, weight=class_weights, label_smoothing=label_smoothing
                    ) + (1.0 - lam) * F.cross_entropy(
                        logits, y_b, weight=class_weights, label_smoothing=label_smoothing
                    )
                else:
                    logits = model(images)
                    loss = F.cross_entropy(
                        logits, labels, weight=class_weights, label_smoothing=label_smoothing
                    )

            running_loss += float(loss.detach().item()) * bs
            n_samples += bs

            scaled_loss = loss / grad_accum
            scaler.scale(scaled_loss).backward()

            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == num_micro_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if ema_wrapper is not None:
                    ema_wrapper.update(model)

        eval_model = ema_wrapper.module() if ema_wrapper is not None else model
        val_logits, val_probs, val_labels = predict_preloaded(eval_model, val_split, eval_tf, eval_bs, device, use_amp)
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = float(accuracy_score(val_labels, val_preds))
        val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        train_loss = running_loss / max(1, n_samples)
        ep_sec = time.time() - ep_t0

        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": eval_model.state_dict(),
                    "arch": arch,
                    "run_name": run_name,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_val_f1,
                    "use_ema": use_ema,
                },
                best_ckpt_path,
            )

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_f1, 6),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "epoch_seconds": round(ep_sec, 2),
                "is_best": bool(is_best),
            }
        )
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} "
            f"| val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f} "
            f"| {ep_sec:.1f}s{' *BEST*' if is_best else ''}",
            flush=True,
        )

    # Load best checkpoint and evaluate once on val and test
    ckpt = load_torch_checkpoint(best_ckpt_path, map_location=device)
    eval_model = create_screening_model(arch=arch, num_classes=6, pretrained=False, drop_path_rate=drop_path_rate).to(device)
    eval_model.load_state_dict(ckpt["model_state_dict"])

    val_logits, val_probs, val_labels = predict_preloaded(eval_model, val_split, eval_tf, eval_bs, device, use_amp)
    test_logits, test_probs, test_labels = predict_preloaded(eval_model, test_split, eval_tf, eval_bs, device, use_amp)

    val_preds = np.argmax(val_probs, axis=1)
    test_preds = np.argmax(test_probs, axis=1)

    val_acc = float(accuracy_score(val_labels, val_preds))
    val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
    test_acc = float(accuracy_score(test_labels, test_preds))
    test_f1 = float(f1_score(test_labels, test_preds, average="macro", zero_division=0))

    np.save(run_dir / "val_logits.npy", val_logits.astype(np.float32))
    np.save(run_dir / "val_probs.npy", val_probs.astype(np.float32))
    np.save(run_dir / "test_logits.npy", test_logits.astype(np.float32))
    np.save(run_dir / "test_probs.npy", test_probs.astype(np.float32))
    pd.DataFrame(history_rows).to_csv(run_dir / "history.csv", index=False)

    total_sec = time.time() - t0
    summary = {
        "run_name": run_name,
        "arch": arch,
        "seed": seed,
        "epochs": epochs,
        "peak_lr": peak_lr,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "drop_path_rate": drop_path_rate,
        "cutmix_prob": cutmix_prob,
        "use_ema": use_ema,
        "ema_decay": ema_decay if use_ema else None,
        "effective_batch_size": effective_batch_size,
        "micro_batch_size": micro_batch_size,
        "best_epoch": best_epoch,
        "val_acc": round(val_acc, 6),
        "val_macro_f1": round(val_f1, 6),
        "test_acc": round(test_acc, 6),
        "test_macro_f1": round(test_f1, 6),
        "total_seconds": round(total_sec, 2),
        "checkpoint_path": str(best_ckpt_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"--> Finished {run_name} seed={seed}: best_ep={best_epoch} | "
        f"val_acc={val_acc:.4f}, val_f1={val_f1:.4f} | "
        f"test_acc={test_acc:.4f}, test_f1={test_f1:.4f} ({total_sec:.1f}s)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single dental screening model run.")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--arch", type=str, required=True, choices=["resnet50", "efficientnet_b2", "convnext_tiny"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--peak-lr", type=float, default=2e-4)
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--cutmix-prob", type=float, default=0.0)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--effective-batch-size", type=int, default=64)
    parser.add_argument("--micro-batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--splits-dir", type=Path, default=Path("ai/splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("ai/checkpoints"))
    args = parser.parse_args()

    train_single_run(
        run_name=args.run_name,
        arch=args.arch,
        seed=args.seed,
        epochs=args.epochs,
        peak_lr=args.peak_lr,
        drop_path_rate=args.drop_path,
        cutmix_prob=args.cutmix_prob,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        effective_batch_size=args.effective_batch_size,
        micro_batch_size=args.micro_batch_size,
        num_workers=args.num_workers,
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
