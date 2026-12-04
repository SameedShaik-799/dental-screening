"""Production inference module (with optional ConvNeXt Grad-CAM attention overlay)."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from ai.models.factory import create_screening_model
from ai.utils.checkpoints import load_torch_checkpoint

SCREENING_DISCLAIMER = (
    "Screening aid only, not a diagnosis; consult a dentist. "
    "This tool does not replace a clinical examination."
)


class DentalScreeningPredictor:
    """Loads saved ConvNeXt-Tiny Recipe artifacts once at startup and serves predictions."""

    REQUIRED_FILES = (
        "convnext_recipe.pt",
        "label_map.json",
        "training_config.json",
        "temperature.json",
        "model_version.txt",
    )

    def __init__(
        self,
        artifacts_dir: str | Path,
        confidence_threshold: float | None = None,
        device: str | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        for fname in self.REQUIRED_FILES:
            fpath = self.artifacts_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Required model artifact '{fname}' not found in {self.artifacts_dir}"
                )

        raw_label_map = json.loads((self.artifacts_dir / "label_map.json").read_text(encoding="utf-8"))
        self.label_map: dict[int, str] = {int(k): str(v) for k, v in raw_label_map.items()}
        self.class_names: list[str] = [self.label_map[i] for i in range(len(self.label_map))]

        self.config: dict[str, Any] = json.loads(
            (self.artifacts_dir / "training_config.json").read_text(encoding="utf-8")
        )
        temp_info: dict[str, Any] = json.loads(
            (self.artifacts_dir / "temperature.json").read_text(encoding="utf-8")
        )
        self.temperature: float = float(
            self.config.get("temperature", temp_info.get("temperature", 1.0))
        )
        if self.temperature <= 0:
            raise ValueError(f"Invalid temperature value: {self.temperature}")

        self.model_version: str = (
            self.artifacts_dir / "model_version.txt"
        ).read_text(encoding="utf-8").strip() or str(self.config.get("model_version", "1.0.0"))
        self.model_name: str = str(self.config.get("model_name", "ConvNeXt-Tiny-Recipe"))
        self.confidence_threshold: float = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else float(self.config.get("confidence_threshold", 0.60))
        )

        image_size = int(self.config.get("image_size", 224))
        mean = tuple(self.config.get("imagenet_mean", [0.485, 0.456, 0.406]))
        std = tuple(self.config.get("imagenet_std", [0.229, 0.224, 0.225]))

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        arch = str(self.config.get("arch", "convnext_tiny"))
        drop_path = float(self.config.get("drop_path_rate", 0.1))
        self.model: nn.Module = create_screening_model(
            arch=arch,
            num_classes=len(self.class_names),
            pretrained=False,
            drop_path_rate=drop_path,
        )
        ckpt = load_torch_checkpoint(self.artifacts_dir / "convnext_recipe.pt", map_location=self.device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval().to(self.device)
        self.image_size = image_size

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB")
        return self.transform(rgb).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict[str, Any]:
        tensor = self.preprocess(image)
        logits = self.model(tensor)
        scaled_logits = logits / self.temperature
        probs = torch.softmax(scaled_logits, dim=-1).squeeze(0).cpu().numpy()

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        class_probs = {
            cls_name: round(float(probs[i]), 6)
            for i, cls_name in enumerate(self.class_names)
        }
        return {
            "predicted_class": self.class_names[top_idx],
            "class_probabilities": class_probs,
            "confidence": round(confidence, 6),
            "low_confidence": bool(confidence < self.confidence_threshold),
            "confidence_threshold": self.confidence_threshold,
            "model": self.model_name,
            "model_version": self.model_version,
            "temperature": round(self.temperature, 6),
            "disclaimer": SCREENING_DISCLAIMER,
        }

    def generate_gradcam_overlay(self, image: Image.Image, target_class_idx: int | None = None) -> str:
        """
        Compute Grad-CAM attention overlay for the ConvNeXt-Tiny final spatial stage.
        Returns a base64-encoded PNG data URI. Unvalidated attention aid (FR-07).
        """
        target_layer = self.model.stages[-1] if hasattr(self.model, "stages") else None
        if target_layer is None:
            raise RuntimeError("Grad-CAM target layer 'stages[-1]' not found on model.")

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            activations.append(out)

        def bwd_hook(_module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
            gradients.append(grad_out[0])

        h1 = target_layer.register_forward_hook(fwd_hook)
        h2 = target_layer.register_full_backward_hook(bwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            tensor = self.preprocess(image).requires_grad_(True)
            logits = self.model(tensor) / self.temperature
            if target_class_idx is None:
                target_class_idx = int(torch.argmax(logits, dim=1).item())
            score = logits[0, target_class_idx]
            score.backward()

            act = activations[0].detach()[0]  # (C, H, W)
            grad = gradients[0].detach()[0]   # (C, H, W)
            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=0))
            if cam.max() > 0:
                cam = cam / cam.max()
            cam_np = F.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze().cpu().numpy()

            base_img = np.asarray(
                image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            heatmap = cm.get_cmap("jet")(cam_np)[:, :, :3].astype(np.float32)
            blended = np.clip(0.58 * base_img + 0.42 * heatmap, 0.0, 1.0)
            out_pil = Image.fromarray((blended * 255).astype(np.uint8))

            buf = io.BytesIO()
            out_pil.save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/png;base64,{encoded}"
        finally:
            h1.remove()
            h2.remove()
            self.model.zero_grad(set_to_none=True)
