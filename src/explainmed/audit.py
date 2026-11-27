"""Main evaluation + explainability audit on the held-out RSNA test split.

    python -m explainmed.audit --ckpt runs/densenet121/best.pt --out reports/densenet121

Produces
  metrics.json        classification metrics with 95% bootstrap CIs, subgroup results
  localisation.json   Grad-CAM / Grad-CAM++ vs. baselines on radiologist boxes
  anatomy.json        saliency mass inside vs. outside the lung fields
  per_image.csv       every test image: prob, prediction, all saliency scores, auto-category
  cams.npz            saliency maps (float16, 112 px) for figures and the rater sheet
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import ChestXrayDataset, box_mask, load_boxes, load_rsna_split
from .explain import Explainer
from .lungs import cached_lung_masks
from .metrics import (bootstrap_ci, energy_in_region, localisation_scores, mean_ci, point_metrics,
                      threshold_youden)
from .model import load_checkpoint
from .train import predict
from .utils import device, save_json, seed_everything

SRC = 256  # resolution of the prepared PNGs / boxes.csv


def compute_cams(explainer: Explainer, ds: ChestXrayDataset, bs: int = 32) -> np.ndarray:
    out = []
    for x, _ in DataLoader(ds, bs, shuffle=False):
        out.append(explainer(x).astype(np.float32))
    return np.concatenate(out)


def prior_map(boxes: pd.DataFrame, ids: list[str], size: int) -> np.ndarray:
    """Spatial prior: mean radiologist-box mask over *training* positives.
    A saliency method must beat this to show it is image-specific."""
    b = boxes[boxes.patientId.isin(ids)]
    acc = np.zeros((size, size))
    for _, g in b.groupby("patientId"):
        acc += box_mask(g, SRC, size)
    return acc / max(b.patientId.nunique(), 1)


def center_gaussian(size: int, sigma: float = 0.25) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1) - 0.5
    return np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))


def auto_category(cam: np.ndarray, lung: np.ndarray | None, box: np.ndarray | None) -> str:
    """Automatic proxy for the manual rubric, based on where the saliency peak lands."""
    y, x = np.unravel_index(np.argmax(cam), cam.shape)
    if box is not None and box[y, x]:
        return "A_on_target"
    if lung is None:
        return "unknown"
    return "B_in_lung" if lung[y, x] else "C_outside_lung"


def summarise(df: pd.DataFrame, cols: list[str]) -> dict:
    return {c: mean_ci(df[c].values) for c in cols}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lung-max", type=int, default=0,
                    help="cap on images for lung analysis (0 = all). Positives are always kept.")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0, help="subsample val/test for a quick smoke test")
    a = ap.parse_args()
    seed_everything(0)
    dev = device()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    model, cfg = load_checkpoint(a.ckpt, dev)
    data_dir, size = Path(cfg["data_dir"]), cfg["img_size"]
    img_dir = data_dir / "images"

    # ---------------- classification ---------------- #
    va_df, te_df = load_rsna_split(data_dir, "val"), load_rsna_split(data_dir, "test")
    if a.limit:  # smoke-test mode
        va_df = va_df.sample(a.limit, random_state=0).reset_index(drop=True)
        te_df = te_df.sample(a.limit, random_state=0).reset_index(drop=True)
    va = ChestXrayDataset(va_df, img_dir, size)
    te = ChestXrayDataset(te_df, img_dir, size)
    pv, yv = predict(model, DataLoader(va, 64), dev)
    pt, yt = predict(model, DataLoader(te, 64), dev)
    thr = threshold_youden(yv, pv)
    te_df["prob"], te_df["pred"] = pt, (pt >= thr).astype(int)

    metrics = {"threshold_from_val": thr, "val_auroc": point_metrics(yv, pv, thr)["auroc"],
               "test": bootstrap_ci(yt, pt, thr, a.n_boot), "subgroups": {}}
    for col in ("view", "sex"):
        for g, sub in te_df.groupby(col):
            metrics["subgroups"][f"{col}={g}"] = {**point_metrics(sub.label.values, sub.prob.values, thr),
                                                  "prevalence": float(sub.label.mean())}
    te_df["age_band"] = pd.cut(te_df.age, [0, 40, 60, 200], labels=["<40", "40-59", "60+"])
    for g, sub in te_df.groupby("age_band", observed=True):
        metrics["subgroups"][f"age={g}"] = {**point_metrics(sub.label.values, sub.prob.values, thr),
                                            "prevalence": float(sub.label.mean())}
    # False-positive rate on the two kinds of negatives RSNA distinguishes
    neg = te_df[te_df.label == 0]
    metrics["fp_rate_by_negative_class"] = neg.groupby("class")["pred"].mean().to_dict()
    save_json(metrics, out / "metrics.json")
    print(f"test AUROC {metrics['test']['auroc']['value']:.3f} "
          f"[{metrics['test']['auroc']['lo']:.3f}, {metrics['test']['auroc']['hi']:.3f}]")

    # ---------------- saliency ---------------- #
    cams = {m: compute_cams(Explainer(model, cfg["arch"], m), te) for m in ("gradcam", "gradcam++")}

    boxes = load_boxes(data_dir)
    tr_ids = load_rsna_split(data_dir, "train").query("label == 1").patientId.tolist()
    baselines = {"prior_map": prior_map(boxes, tr_ids, size), "center_gaussian": center_gaussian(size)}
    np.save(out / "prior_map.npy", baselines["prior_map"])

    # lung masks: all positives + (optionally capped) negatives
    rng = np.random.default_rng(0)
    pos_idx = np.where(te_df.label == 1)[0]; neg_idx = np.where(te_df.label == 0)[0]
    if a.lung_max and a.lung_max < len(te_df):
        neg_idx = np.sort(rng.choice(neg_idx, max(a.lung_max - len(pos_idx), 0), replace=False))
    lung_idx = np.sort(np.concatenate([pos_idx, neg_idx]))
    lung_ids = te_df.patientId.values[lung_idx].tolist()
    lungs = cached_lung_masks(lung_ids, img_dir, out / "lung_masks.npz", size, dev)
    lung_of = dict(zip(lung_idx.tolist(), lungs))

    rows = []
    for i, r in te_df.iterrows():
        row = {"patientId": r.patientId}
        bm = box_mask(boxes[boxes.patientId == r.patientId], SRC, size) if r.label == 1 else None
        lung = lung_of.get(i)
        for m, c in cams.items():
            cam = c[i]
            if bm is not None:
                for k, v in localisation_scores(cam, bm).items():
                    row[f"{m}/{k}"] = v
            if lung is not None:
                row[f"{m}/energy_in_lungs"] = energy_in_region(cam, lung)
                row[f"{m}/peak_in_lungs"] = float(lung[np.unravel_index(cam.argmax(), cam.shape)])
            row[f"{m}/category"] = auto_category(cam, lung, bm)
        if bm is not None:
            for b, bmap in baselines.items():
                for k, v in localisation_scores(bmap, bm).items():
                    row[f"{b}/{k}"] = v
        if lung is not None:
            row["lung_area_frac"] = float(lung.mean())
        rows.append(row)
    per = te_df.merge(pd.DataFrame(rows), on="patientId")
    per.to_csv(out / "per_image.csv", index=False)

    # ---------------- localisation summary ---------------- #
    pos = per[per.label == 1]
    loc = {"n_positive_images": int(len(pos)), "methods": {}}
    for m in ("gradcam", "gradcam++", "prior_map", "center_gaussian"):
        cols = [f"{m}/pointing_game", f"{m}/energy_in_box", f"{m}/iou@0.5"]
        loc["methods"][m] = {"all_positives": summarise(pos, cols),
                             "true_positives": summarise(pos[pos.pred == 1], cols),
                             "false_negatives": summarise(pos[pos.pred == 0], cols)}
    loc["chance_energy_in_box"] = mean_ci(pos["gradcam/box_area_frac"].values)
    save_json(loc, out / "localisation.json")

    # ---------------- anatomy summary ---------------- #
    lungd = per.dropna(subset=["gradcam/energy_in_lungs"])
    outcome = np.select([(lungd.label == 1) & (lungd.pred == 1), (lungd.label == 0) & (lungd.pred == 1),
                         (lungd.label == 1) & (lungd.pred == 0)], ["TP", "FP", "FN"], "TN")
    lungd = lungd.assign(outcome=outcome)
    anat = {"n_images": int(len(lungd)), "chance_energy_in_lungs": mean_ci(lungd.lung_area_frac.values),
            "by_method": {}}
    for m in ("gradcam", "gradcam++"):
        anat["by_method"][m] = {
            "energy_in_lungs": mean_ci(lungd[f"{m}/energy_in_lungs"].values),
            "peak_in_lungs": mean_ci(lungd[f"{m}/peak_in_lungs"].values),
            "frac_mostly_outside_lungs(<0.5)": float((lungd[f"{m}/energy_in_lungs"] < 0.5).mean()),
            "by_outcome": {o: {"energy_in_lungs": mean_ci(g[f"{m}/energy_in_lungs"].values),
                               "peak_in_lungs": mean_ci(g[f"{m}/peak_in_lungs"].values)}
                           for o, g in lungd.groupby("outcome")},
            "auto_category_counts": {o: g[f"{m}/category"].value_counts().to_dict()
                                     for o, g in lungd.groupby("outcome")},
        }
    save_json(anat, out / "anatomy.json")

    small = {m: np.stack([cv2.resize(c, (112, 112)) for c in v]).astype(np.float16) for m, v in cams.items()}
    np.savez_compressed(out / "cams.npz", ids=te_df.patientId.values, **{m.replace("+", "p"): v for m, v in small.items()})
    print("audit written to", out)


if __name__ == "__main__":
    main()
