"""External validation on a different population and hospital (Kermany paediatric test set).

    python -m explainmed.external --ckpt runs/densenet121/best.pt --audit reports/densenet121 \
        --data data/kermany256

The decision threshold is the one chosen on the RSNA validation split, i.e.
the model is deployed unchanged. Also reports where Grad-CAM attention falls
relative to the lungs on the external images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from .audit import compute_cams
from .data import ChestXrayDataset
from .explain import Explainer
from .lungs import cached_lung_masks
from .metrics import bootstrap_ci, energy_in_region, mean_ci
from .model import load_checkpoint
from .train import predict
from .utils import device, save_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    dev = device()
    model, cfg = load_checkpoint(a.ckpt, dev)
    audit, data = Path(a.audit), Path(a.data)
    thr = json.loads((audit / "metrics.json").read_text())["threshold_from_val"]
    meta = pd.read_csv(data / "metadata.csv")
    ds = ChestXrayDataset(meta, data / "images", cfg["img_size"])
    p, y = predict(model, DataLoader(ds, 64), dev)
    res = {"dataset": "Kermany 2018 paediatric test split", "n": int(len(y)), "prevalence": float(y.mean()),
           "threshold_from_rsna_val": thr, "metrics": bootstrap_ci(y, p, thr, 1000)}
    # Recalibrated operating point (oracle, for reference only — uses external labels)
    from .metrics import threshold_youden
    res["oracle_threshold"] = threshold_youden(y, p)

    cams = compute_cams(Explainer(model, cfg["arch"]), ds)
    lungs = cached_lung_masks(meta.patientId.tolist(), data / "images", audit / "external_lung_masks.npz",
                              cfg["img_size"], dev)
    e = np.array([energy_in_region(c, m) for c, m in zip(cams, lungs)])
    pk = np.array([float(m[np.unravel_index(c.argmax(), c.shape)]) for c, m in zip(cams, lungs)])
    res["gradcam_energy_in_lungs"] = mean_ci(e)
    res["gradcam_peak_in_lungs"] = mean_ci(pk)
    res["chance_energy_in_lungs"] = mean_ci(lungs.mean(axis=(1, 2)))
    meta = meta.assign(prob=p, energy_in_lungs=e, peak_in_lungs=pk)
    meta.to_csv(audit / "external_per_image.csv", index=False)
    np.savez_compressed(audit / "external_cams.npz", ids=meta.patientId.values,
                        gradcam=np.stack([c[::2, ::2] for c in cams]).astype(np.float16))
    save_json(res, audit / "external.json")
    print(f"external AUROC {res['metrics']['auroc']['value']:.3f}; "
          f"sens {res['metrics']['sensitivity']['value']:.3f} spec {res['metrics']['specificity']['value']:.3f}")


if __name__ == "__main__":
    main()
