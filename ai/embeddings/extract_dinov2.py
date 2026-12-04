"""Phase 2: Extract 5-view L2-normalized DINOv2 ViT-S/14 embeddings at 224x224."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


class ManifestImageDataset(Dataset):
    def __init__(self, df: pd.DataFrame, image_size: int = 224) -> None:
        self.paths = df["abs_path"].astype(str).tolist()
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
            return self.transform(rgb)


@torch.no_grad()
def extract_embeddings(
    manifest_csv: Path,
    embeddings_out: Path,
    index_out: Path,
    batch_size: int = 64,
    num_workers: int = 4,
    model_name: str = "vit_small_patch14_dinov2.lvd142m",
) -> None:
    df = pd.read_csv(manifest_csv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Extracting DINOv2 ({model_name}) 5-view embeddings on {device} for {len(df)} images...")

    model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=224)
    model.eval().to(device)

    dataset = ManifestImageDataset(df, image_size=224)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    all_embs: list[np.ndarray] = []
    use_amp = device.type == "cuda"

    for batch in tqdm(loader, desc="DINOv2 5-view"):
        batch = batch.to(device, non_blocking=True)
        # 5 views: identity, hflip, vflip, rot90, rot270
        views = [
            batch,
            torch.flip(batch, dims=[-1]),
            torch.flip(batch, dims=[-2]),
            torch.rot90(batch, k=1, dims=[-2, -1]),
            torch.rot90(batch, k=3, dims=[-2, -1]),
        ]
        view_feats: list[torch.Tensor] = []
        with torch.amp.autocast("cuda", enabled=use_amp):
            for v in views:
                feat = model(v)
                feat = F.normalize(feat.float(), p=2, dim=-1)
                view_feats.append(feat)
        # Shape: (B, 5, D)
        stacked = torch.stack(view_feats, dim=1).cpu().numpy().astype(np.float32)
        all_embs.append(stacked)

    embeddings = np.concatenate(all_embs, axis=0)
    embeddings_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_out, embeddings)

    idx_df = df.copy()
    idx_df.insert(0, "emb_idx", np.arange(len(idx_df)))
    idx_df.to_csv(index_out, index=False)
    print(f"Saved embeddings {embeddings.shape} to {embeddings_out}")
    print(f"Saved embedding index to {index_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 5-view DINOv2 ViT-S/14 embeddings.")
    parser.add_argument("--manifest-csv", type=Path, default=Path("ai/dataset/clean_md5_manifest.csv"))
    parser.add_argument("--embeddings-out", type=Path, default=Path("ai/dataset/embeddings.npy"))
    parser.add_argument("--index-out", type=Path, default=Path("ai/dataset/embeddings_index.csv"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()
    extract_embeddings(
        manifest_csv=args.manifest_csv,
        embeddings_out=args.embeddings_out,
        index_out=args.index_out,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
