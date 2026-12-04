"""Model factory and Exponential Moving Average (EMA) wrapper."""
from __future__ import annotations

import copy
from typing import Literal

import timm
import torch
import torch.nn as nn

SupportedArch = Literal["resnet50", "efficientnet_b2", "convnext_tiny"]

ARCH_TIMM_MAP: dict[str, str] = {
    "resnet50": "resnet50",
    "efficientnet_b2": "efficientnet_b2",
    "convnext_tiny": "convnext_tiny",
}


def create_screening_model(
    arch: str,
    num_classes: int = 6,
    pretrained: bool = True,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    if arch not in ARCH_TIMM_MAP:
        raise ValueError(f"Unsupported architecture '{arch}'. Expected one of {list(ARCH_TIMM_MAP)}")
    timm_name = ARCH_TIMM_MAP[arch]
    kwargs: dict = {"pretrained": pretrained, "num_classes": num_classes}
    # ResNet50 in timm may or may not use drop_path_rate; ConvNeXt/EfficientNet support it cleanly.
    if drop_path_rate > 0.0 or arch == "convnext_tiny":
        kwargs["drop_path_rate"] = drop_path_rate
    return timm.create_model(timm_name, **kwargs)


class ModelEMA:
    """Exponential Moving Average of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.998) -> None:
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        esd = self.ema.state_dict()
        for k, ema_v in esd.items():
            model_v = msd[k]
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v.detach(), alpha=1.0 - self.decay)
            else:
                ema_v.copy_(model_v)

    def module(self) -> nn.Module:
        return self.ema
