"""Lung-field segmentation with the pretrained torchxrayvision PSPNet (ChestX-Det).

Used as an *anatomical* reference: saliency mass outside both lungs is, for a
pneumonia classifier, attention on something other than lung parenchyma
(text markers, borders, devices, shoulders, abdomen).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

_LUNG_IDX = None


def load_segmenter(device: str = "cpu"):
    global _LUNG_IDX
    import torchxrayvision as xrv

    seg = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
    _LUNG_IDX = [seg.targets.index("Left Lung"), seg.targets.index("Right Lung")]
    return seg


@torch.no_grad()
def lung_masks(seg, grays: list[np.ndarray], out_size: int, device: str = "cpu",
               batch: int = 8) -> np.ndarray:
    """grays: list of uint8 HxW radiographs → (N,out_size,out_size) bool lung masks."""
    masks = []
    for i in range(0, len(grays), batch):
        x = np.stack([cv2.resize(g, (512, 512), interpolation=cv2.INTER_AREA) for g in grays[i:i + batch]])
        x = torch.from_numpy(x).float().unsqueeze(1).to(device)
        x = (x / 255.0) * 2048 - 1024          # torchxrayvision expects [-1024, 1024]
        logits = seg(x)[:, _LUNG_IDX]           # (B,2,512,512)
        m = (torch.sigmoid(logits) > 0.5).any(1).float()
        m = torch.nn.functional.interpolate(m.unsqueeze(1), size=(out_size, out_size), mode="nearest")
        masks.append(m.squeeze(1).bool().cpu().numpy())
    return np.concatenate(masks)


def cached_lung_masks(ids: list[str], image_dir: str | Path, cache: str | Path,
                      out_size: int, device: str = "cpu") -> np.ndarray:
    """Compute once and cache to `cache` (.npz keyed by image id order)."""
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["ids"]) == list(ids):
            return z["masks"]
    seg = load_segmenter(device)
    grays = [cv2.imread(str(Path(image_dir) / f"{i}.png"), cv2.IMREAD_GRAYSCALE) for i in ids]
    masks = lung_masks(seg, grays, out_size, device)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=np.array(ids), masks=masks)
    return masks
