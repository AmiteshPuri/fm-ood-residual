"""Model registry: name -> velocity network."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from models.unet import VelocityUNet


def build_model(name: str, **kwargs: Any) -> nn.Module:
    name = name.lower()
    if name == "unet":
        return VelocityUNet(**kwargs)
    raise ValueError(f"unknown model.name '{name}'; options: ['unet']")
