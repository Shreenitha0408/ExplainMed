"""Model-parameter randomisation test for the saliency method (Adebayo et al., NeurIPS 2018).

    python -m explainmed.sanity --ckpt runs/densenet121/best.pt --audit reports/densenet121

Weights are re-initialised cumulatively from the classifier head down to the
stem. If Grad-CAM truly depends on what the model learned, its maps should
decorrelate from the trained-model maps as more layers are randomised. Maps
that stay similar would mean the "explanation" mostly reflects image structure
or architecture, not the learned decision function.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from .audit import compute_cams
from .data import ChestXrayDataset
from .explain import Explainer, randomize_layers
from .model import load_checkpoint
from .utils import device, save_json, seed_everything

CASCADE = {
    "densenet121": ["classifier", "features.norm5", "features.denseblock4", "features.denseblock3",
                    "features.denseblock2", "features.denseblock1", "features.conv0"],
    "resnet18": ["fc", "layer4", "layer3", "layer2", "layer1", "conv1"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    seed_everything(0)
    dev = device()
    model, cfg = load_checkpoint(a.ckpt, dev)
    per = pd.read_csv(Path(a.audit) / "per_image.csv")
    sample = per[per.label == 1].sample(a.n, random_state=0)
    ds = ChestXrayDataset(sample, Path(cfg["data_dir"]) / "images", cfg["img_size"])

    ref = compute_cams(Explainer(model, cfg["arch"]), ds)
    out = {"n_images": a.n, "layers": [], "spearman": [], "spearman_ci": [], "top10pct_overlap": [],
           "frac_constant_maps": []}
    k = int(0.1 * ref[0].size)
    for layer in CASCADE[cfg["arch"]]:
        rnd = randomize_layers(model, cfg["arch"], layer)
        cams = compute_cams(Explainer(rnd, cfg["arch"]), ds)
        rho, ov = [], []
        out["frac_constant_maps"].append(float(np.mean([c.max() - c.min() < 1e-6 for c in cams])))
        for r, c in zip(ref, cams):
            # a constant (all-zero) map carries no ranking information → similarity 0
            s = 0.0 if c.max() - c.min() < 1e-6 else spearmanr(r.ravel(), c.ravel()).statistic
            rho.append(0.0 if np.isnan(s) else s)
            tr, tc = set(np.argsort(r.ravel())[-k:]), set(np.argsort(c.ravel())[-k:])
            ov.append(len(tr & tc) / k)
        out["layers"].append(layer)
        out["spearman"].append(float(np.mean(rho)))
        out["spearman_ci"].append([float(x) for x in np.percentile(rho, [2.5, 97.5])])
        out["top10pct_overlap"].append(float(np.mean(ov)))
        print(f"randomised down to {layer:24s} spearman {np.mean(rho):.3f}  top-10% overlap {np.mean(ov):.3f}")
        np.save(Path(a.audit) / f"sanity_{layer}.npy", cams[:6].astype(np.float16))
    np.save(Path(a.audit) / "sanity_reference.npy", ref[:6].astype(np.float16))
    save_json({**out, "ids": sample.patientId.tolist()[:6]}, Path(a.audit) / "sanity.json")


if __name__ == "__main__":
    main()
