"""Shortcut probes: does the classifier need the lungs, and does it encode acquisition view?

    python -m explainmed.shortcuts --ckpt runs/densenet121/best.pt --audit reports/densenet121

1. Lung occlusion. Re-score the test images (those with lung masks from the
   audit) with (a) lungs replaced by the image mean and (b) everything *except*
   the lungs replaced. A model that reads pneumonia from lung parenchyma should
   fall to chance in (a) and keep most performance in (b).
2. View-position confound. RSNA mixes AP (portable, often in-patient) and PA
   (standing, often out-patient) films, and pneumonia prevalence differs a lot
   between them. We report how well view alone predicts the label, how well the
   model's score predicts view, and the model's AUROC *within* each view.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .data import build_transform, load_gray
from .metrics import bootstrap_ci
from .model import load_checkpoint
from .train import predict
from .utils import device, save_json


class MaskedDataset(Dataset):
    def __init__(self, frame, image_dir, masks, img_size, mode):
        self.f, self.dir, self.masks, self.mode = frame.reset_index(drop=True), Path(image_dir), masks, mode
        self.tf = build_transform(img_size, train=False)
        self.y = torch.tensor(self.f.label.values, dtype=torch.float32)

    def __len__(self):
        return len(self.f)

    def __getitem__(self, i):
        img = load_gray(self.dir / f"{self.f.patientId[i]}.png").astype(np.float32)
        m = cv2.resize(self.masks[i].astype(np.uint8), img.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
        if self.mode == "lungs_occluded":
            img[m] = img.mean()
        elif self.mode == "only_lungs":
            img[~m] = img.mean()
        x = torch.from_numpy(img.astype(np.uint8)).unsqueeze(0).expand(3, -1, -1).contiguous()
        return self.tf(x), self.y[i]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--audit", required=True, help="output folder of explainmed.audit")
    a = ap.parse_args()
    dev = device()
    model, cfg = load_checkpoint(a.ckpt, dev)
    audit = Path(a.audit)
    per = pd.read_csv(audit / "per_image.csv")
    thr = __import__("json").loads((audit / "metrics.json").read_text())["threshold_from_val"]

    z = np.load(audit / "lung_masks.npz", allow_pickle=True)
    frame = per.set_index("patientId").loc[list(z["ids"])].reset_index()
    img_dir = Path(cfg["data_dir"]) / "images"

    res = {"n_images": int(len(frame)), "prevalence": float(frame.label.mean()), "occlusion": {}}
    for mode in ("original", "lungs_occluded", "only_lungs"):
        ds = MaskedDataset(frame, img_dir, z["masks"], cfg["img_size"], mode)
        p, y = predict(model, DataLoader(ds, 64), dev)
        r = bootstrap_ci(y, p, thr, n_boot=500)
        res["occlusion"][mode] = {"auroc": r["auroc"], "sensitivity": r["sensitivity"],
                                  "specificity": r["specificity"], "mean_prob": float(p.mean())}
        print(mode, f"AUROC {r['auroc']['value']:.3f}")

    # ---- view-position confound (full test split) ----
    view_ap = (per.view == "AP").astype(int).values
    res["view"] = {
        "prevalence_by_view": per.groupby("view").label.mean().to_dict(),
        "share_AP_by_label": per.assign(ap=per.view == "AP").groupby("label").ap.mean().to_dict(),
        "auroc_label_from_view_only": float(roc_auc_score(per.label, view_ap)),
        "auroc_model_score_predicts_view": float(roc_auc_score(view_ap, per.prob)),
        "auroc_model_score_predicts_view_among_negatives":
            float(roc_auc_score(view_ap[per.label == 0], per.prob[per.label == 0])),
        "model_auroc_overall": float(roc_auc_score(per.label, per.prob)),
        "model_auroc_within_view": {v: float(roc_auc_score(g.label, g.prob)) for v, g in per.groupby("view")},
    }
    save_json(res, audit / "shortcuts.json")
    print(res["view"])


if __name__ == "__main__":
    main()
