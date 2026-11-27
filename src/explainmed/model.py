"""Backbone construction and Grad-CAM target-layer lookup."""
from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn


def build_model(arch: str = "densenet121", pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained CNN with a single logit (P(pneumonia) = sigmoid(logit))."""
    return timm.create_model(arch, pretrained=pretrained, num_classes=1)


def gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last spatial feature map before global pooling — the standard Grad-CAM layer."""
    if arch.startswith("densenet"):
        return model.features.norm5
    if arch.startswith("resnet"):
        return model.layer4[-1]
    if arch.startswith("efficientnet"):
        return model.conv_head
    raise ValueError(f"No Grad-CAM layer registered for {arch}")


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["arch"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg
