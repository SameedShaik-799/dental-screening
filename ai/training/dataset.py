"""PyTorch dataset, augmentations, and inverse-sqrt class weights."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.io as tvio
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class PreloadedSplit:
    images_u8: torch.Tensor
    labels: torch.Tensor


@dataclass
class PreloadedSplitsBundle:
    train: PreloadedSplit
    val: PreloadedSplit
    test: PreloadedSplit
    class_weights: torch.Tensor


def _preload_csv(csv_path: Path, size: int = 256) -> PreloadedSplit:
    df = pd.read_csv(csv_path)
    paths = df["path"].astype(str).tolist()
    labels = torch.tensor(df["class_idx"].to_numpy(dtype=np.int64), dtype=torch.long)
    imgs = torch.empty((len(paths), 3, size, size), dtype=torch.uint8)
    for i, p in enumerate(paths):
        imgs[i] = tvio.read_image(p)
    return PreloadedSplit(images_u8=imgs, labels=labels)


def load_preloaded_splits(splits_dir: Path, size: int = 256) -> PreloadedSplitsBundle:
    train_csv = splits_dir / "train.csv"
    return PreloadedSplitsBundle(
        train=_preload_csv(train_csv, size=size),
        val=_preload_csv(splits_dir / "val.csv", size=size),
        test=_preload_csv(splits_dir / "test.csv", size=size),
        class_weights=compute_sqrt_inverse_class_weights(train_csv, num_classes=6),
    )


def build_gpu_train_transform(image_size: int = 224) -> v2.Compose:
    return v2.Compose(
        [
            v2.RandomResizedCrop(image_size, scale=(0.6, 1.0), antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=15),
            v2.ColorJitter(brightness=0.2, contrast=0.2),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_gpu_eval_transform(image_size: int = 224) -> v2.Compose:
    return v2.Compose(
        [
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_train_transform(image_size: int = 224) -> transforms.Compose:
    """
    Training transform per SRS Section 3.8:
    random 224x224 crop from 256x256 cache via RandomResizedCrop(scale 0.6-1.0),
    horizontal flip, rotation up to 15 deg, brightness & contrast jitter 0.2.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.6, 1.0),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transform(image_size: int = 224) -> transforms.Compose:
    """Evaluation transform per SRS Section 3.8: direct resize to 224x224 + ImageNet norm."""
    return transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class SplitImageDataset(Dataset):
    def __init__(self, csv_path: Path, transform: transforms.Compose, preload_bytes: bool = True) -> None:
        self.df = pd.read_csv(csv_path)
        self.paths = self.df["path"].astype(str).tolist()
        self.labels = self.df["class_idx"].astype(int).tolist()
        self.transform = transform
        self.preload_bytes = preload_bytes
        self._bytes: list[bytes] | None = None
        if preload_bytes:
            self._bytes = [Path(p).read_bytes() for p in self.paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._bytes is not None:
            with Image.open(io.BytesIO(self._bytes[idx])) as img:
                rgb = img.convert("RGB")
                tensor = self.transform(rgb)
        else:
            with Image.open(self.paths[idx]) as img:
                rgb = img.convert("RGB")
                tensor = self.transform(rgb)
        return tensor, self.labels[idx]


def compute_sqrt_inverse_class_weights(train_csv: Path, num_classes: int = 6) -> torch.Tensor:
    """Compute class weights proportional to sqrt(1 / class_freq), normalized to mean 1.0."""
    df = pd.read_csv(train_csv)
    counts = np.bincount(df["class_idx"].to_numpy(dtype=int), minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Zero-count class in {train_csv}: {counts}")
    weights = np.sqrt(1.0 / counts)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)
