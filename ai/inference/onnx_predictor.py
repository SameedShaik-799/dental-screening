"""Lightweight CPU inference for the exported ConvNeXt ONNX artifact."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

from ai.inference.constants import SCREENING_DISCLAIMER


class OnnxDentalScreeningPredictor:
    """Run the trained ConvNeXt model without importing PyTorch at runtime."""

    REQUIRED_FILES = (
        "convnext_recipe.onnx",
        "label_map.json",
        "training_config.json",
        "temperature.json",
        "model_version.txt",
    )
    supports_gradcam = False

    def __init__(
        self,
        artifacts_dir: str | Path,
        confidence_threshold: float | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        for filename in self.REQUIRED_FILES:
            if not (self.artifacts_dir / filename).is_file():
                raise FileNotFoundError(
                    f"Required model artifact '{filename}' not found in {self.artifacts_dir}"
                )

        raw_label_map = json.loads(
            (self.artifacts_dir / "label_map.json").read_text(encoding="utf-8")
        )
        self.label_map = {int(key): str(value) for key, value in raw_label_map.items()}
        self.class_names = [self.label_map[index] for index in range(len(self.label_map))]
        self.config: dict[str, Any] = json.loads(
            (self.artifacts_dir / "training_config.json").read_text(encoding="utf-8")
        )
        temp_info = json.loads(
            (self.artifacts_dir / "temperature.json").read_text(encoding="utf-8")
        )
        self.temperature = float(
            self.config.get("temperature", temp_info.get("temperature", 1.0))
        )
        if self.temperature <= 0:
            raise ValueError(f"Invalid temperature value: {self.temperature}")

        self.model_version = (
            (self.artifacts_dir / "model_version.txt").read_text(encoding="utf-8").strip()
            or str(self.config.get("model_version", "1.0.0"))
        )
        self.model_name = str(self.config.get("model_name", "ConvNeXt-Tiny-Recipe"))
        self.confidence_threshold = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else float(self.config.get("confidence_threshold", 0.60))
        )
        self.image_size = int(self.config.get("image_size", 224))
        self.mean = np.asarray(
            self.config.get("imagenet_mean", [0.485, 0.456, 0.406]), dtype=np.float32
        ).reshape(1, 1, 3)
        self.std = np.asarray(
            self.config.get("imagenet_std", [0.229, 0.224, 0.225]), dtype=np.float32
        ).reshape(1, 1, 3)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.artifacts_dir / "convnext_recipe.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image: Image.Image) -> np.ndarray:
        resized = image.convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        array = np.asarray(resized, dtype=np.float32) / 255.0
        array = (array - self.mean) / self.std
        return np.transpose(array, (2, 0, 1))[None, ...].astype(np.float32, copy=False)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        tensor = self.preprocess(image)
        logits = self.session.run(None, {self.input_name: tensor})[0][0]
        logits = logits.astype(np.float64) / self.temperature
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)

        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        class_probs = {
            class_name: round(float(probs[index]), 6)
            for index, class_name in enumerate(self.class_names)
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

    def generate_gradcam_overlay(
        self, image: Image.Image, target_class_idx: int | None = None
    ) -> str:
        raise NotImplementedError(
            "Grad-CAM is unavailable in the lightweight ONNX deployment."
        )
