"""Export the deployed EMA checkpoint to ONNX for lightweight hosting."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai.inference.predictor import DentalScreeningPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=PROJECT_ROOT / "ai" / "checkpoints" / "deployed",
    )
    args = parser.parse_args()
    predictor = DentalScreeningPredictor(args.artifacts_dir, device="cpu")
    output_path = args.artifacts_dir / "convnext_recipe.onnx"
    sample = torch.zeros(1, 3, predictor.image_size, predictor.image_size, dtype=torch.float32)
    torch.onnx.export(
        predictor.model,
        sample,
        str(output_path),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(
        f"Exported ONNX model '{output_path.name}' "
        f"({output_path.stat().st_size:,} bytes)"
    )


if __name__ == "__main__":
    main()
