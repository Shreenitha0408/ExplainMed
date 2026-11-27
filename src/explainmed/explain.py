"""Saliency methods and visualisation helpers."""
from __future__ import annotations

import copy

import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget
from torch import nn

from .model import gradcam_target_layer

METHODS = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus}


class Explainer:
    """Thin wrapper so every experiment computes saliency the same way.

    The explained quantity is always the pneumonia logit, so maps answer
    "which pixels increased the model's belief in pneumonia?" regardless of
    the final prediction.
    """

    def __init__(self, model: nn.Module, arch: str, method: str = "gradcam"):
        self.model = model.eval()
        self.cam = METHODS[method](model=model, target_layers=[gradcam_target_layer(model, arch)])

    def __call__(self, x: torch.Tensor) -> np.ndarray:
        """x: (B,3,H,W) normalised → (B,H,W) saliency in [0,1]."""
        targets = [BinaryClassifierOutputTarget(1)] * x.shape[0]
        return self.cam(input_tensor=x, targets=targets)


def randomize_layers(model: nn.Module, arch: str, upto: str) -> nn.Module:
    """Cascading model-parameter randomisation (Adebayo et al., 2018).

    Re-initialises weights from the classifier head down to (and including)
    the block named `upto`. Returns a new model; the original is untouched.
    """
    m = copy.deepcopy(model)
    names = [n for n, _ in m.named_modules()]
    start = names.index(upto)
    for name, mod in list(m.named_modules())[start:]:
        if hasattr(mod, "reset_parameters") and name:
            mod.reset_parameters()
    return m.eval()


def overlay(gray_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """RGB uint8 overlay of a saliency map on a grayscale radiograph."""
    h, w = gray_uint8.shape
    cam = cv2.resize(cam, (w, h))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    base = np.repeat(gray_uint8[:, :, None], 3, axis=2)
    return (base * (1 - alpha) + heat * alpha).astype(np.uint8)


def draw_boxes(rgb: np.ndarray, boxes, scale: float, color=(255, 255, 255)) -> np.ndarray:
    out = rgb.copy()
    for r in boxes.itertuples():
        p0 = (int(r.x * scale), int(r.y * scale))
        p1 = (int((r.x + r.width) * scale), int((r.y + r.height) * scale))
        cv2.rectangle(out, p0, p1, color, 2)
    return out
