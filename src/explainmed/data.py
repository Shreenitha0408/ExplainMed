"""Datasets for RSNA (in-distribution) and Kermany (external) chest X-rays."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(img_size: int, train: bool) -> T.Compose:
    """Augmentations are deliberately mild and anatomy-preserving.

    No horizontal flips: the heart sits on the patient's left, so a flipped
    radiograph is anatomically wrong (situs inversus) and teaches the model
    a distribution it will never see.
    """
    ops: list = [T.ToDtype(torch.float32, scale=True)]
    if train:
        ops += [
            T.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.93, 1.07)),
            T.ColorJitter(brightness=0.15, contrast=0.15),
        ]
    ops += [T.Resize((img_size, img_size), antialias=True), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(ops)


def load_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


class ChestXrayDataset(Dataset):
    """Grayscale PNG chest X-rays, replicated to 3 channels for ImageNet backbones.

    Images are cached in RAM as uint8 (≈1.2 GB for all of RSNA at 256 px),
    which removes disk I/O from the training loop on CPU-only machines.
    """

    def __init__(self, frame: pd.DataFrame, image_dir: str | Path, img_size: int,
                 train: bool = False, cache: bool = True, id_col: str = "patientId"):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.id_col = id_col
        self.tf = build_transform(img_size, train)
        self.labels = torch.tensor(self.frame["label"].values, dtype=torch.float32)
        self._cache = None
        if cache:
            self._cache = np.stack([self._read(i) for i in range(len(self.frame))])

    def _read(self, i: int) -> np.ndarray:
        return load_gray(self.image_dir / f"{self.frame.at[i, self.id_col]}.png")

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, i: int):
        img = self._cache[i] if self._cache is not None else self._read(i)
        x = torch.from_numpy(img).unsqueeze(0).expand(3, -1, -1).contiguous()
        return self.tf(x), self.labels[i]


def load_rsna_split(data_dir: str | Path, split: str) -> pd.DataFrame:
    meta = pd.read_csv(Path(data_dir) / "metadata.csv")
    return meta[meta["split"] == split].reset_index(drop=True)


def load_boxes(data_dir: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "boxes.csv")


def box_mask(boxes: pd.DataFrame, src_size: int, out_size: int) -> np.ndarray:
    """Union of a patient's radiologist boxes as a boolean mask at `out_size`."""
    m = np.zeros((out_size, out_size), dtype=bool)
    s = out_size / src_size
    for r in boxes.itertuples():
        x0, y0 = int(np.floor(r.x * s)), int(np.floor(r.y * s))
        x1, y1 = int(np.ceil((r.x + r.width) * s)), int(np.ceil((r.y + r.height) * s))
        m[max(y0, 0):min(y1, out_size), max(x0, 0):min(x1, out_size)] = True
    return m
