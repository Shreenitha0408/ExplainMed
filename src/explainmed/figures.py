"""Publication figures from the audit outputs.

    python -m explainmed.figures --audit reports/densenet121 --data data/rsna256
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .data import load_boxes  # noqa: E402
from .explain import draw_boxes, overlay  # noqa: E402

# Validated categorical palette (fixed order) + neutral ink
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def _j(p: Path) -> dict:
    return json.loads(p.read_text())


def _bar_ci(ax, x, d, color, label, width):
    v = d["value"]; err = [[v - d["lo"]], [d["hi"] - v]]
    ax.bar(x, v, width, color=color, label=label, edgecolor="white", linewidth=2)
    ax.errorbar(x, v, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3)


def fig_roc(audit: Path, out: Path):
    per = pd.read_csv(audit / "per_image.csv")
    fig, ax = plt.subplots(figsize=(4.2, 4))
    m = _j(audit / "metrics.json")["test"]["auroc"]
    fpr, tpr, _ = roc_curve(per.label, per.prob)
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"RSNA test (internal)  AUROC {m['value']:.3f}")
    if (audit / "external_per_image.csv").exists():
        ext = pd.read_csv(audit / "external_per_image.csv")
        e = _j(audit / "external.json")["metrics"]["auroc"]
        fpr, tpr, _ = roc_curve(ext.label, ext.prob)
        ax.plot(fpr, tpr, color=ORANGE, lw=2, label=f"Kermany (external)  AUROC {e['value']:.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01),
           title="Discrimination")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "fig1_roc.png"); plt.close(fig)


def fig_calibration(audit: Path, out: Path):
    per = pd.read_csv(audit / "per_image.csv")
    pt, pp = calibration_curve(per.label, per.prob, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="Perfect calibration")
    ax.plot(pp, pt, color=BLUE, lw=2, marker="o", ms=5, label="DenseNet-121 (RSNA test)")
    ece = _j(audit / "metrics.json")["test"]["ece"]["value"]
    ax.set(xlabel="Mean predicted probability", ylabel="Observed pneumonia rate",
           title=f"Calibration (ECE {ece:.3f})", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out / "fig2_calibration.png"); plt.close(fig)


def fig_localisation(audit: Path, out: Path):
    loc = _j(audit / "localisation.json")
    methods = [("gradcam", "Grad-CAM", BLUE), ("gradcam++", "Grad-CAM++", ORANGE),
               ("prior_map", "Dataset prior map", AQUA), ("center_gaussian", "Centre Gaussian", YELLOW)]
    metrics = [("pointing_game", "Pointing game\n(peak inside box)"), ("energy_in_box", "Energy in box"),
               ("iou@0.5", "IoU @ 0.5·max")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    w = 0.19
    for j, (k, name, col) in enumerate(methods):
        for i, (mk, _) in enumerate(metrics):
            _bar_ci(ax, i + (j - 1.5) * w, loc["methods"][k]["all_positives"][f"{k}/{mk}"], col,
                    name if i == 0 else None, w)
    ch = loc["chance_energy_in_box"]["value"]
    ax.hlines(ch, 1 - 2.2 * w, 1 + 2.2 * w, colors=INK, linestyles=":", lw=1.5, label="Uniform map (chance)")
    ax.set_xticks(range(len(metrics)), [m[1] for m in metrics])
    ax.set(ylim=(0, 1), ylabel="Score (mean, 95% CI)",
           title=f"Agreement with radiologist boxes (n = {loc['n_positive_images']} positive test images)")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.savefig(out / "fig3_localisation.png"); plt.close(fig)


def fig_anatomy(audit: Path, out: Path):
    an = _j(audit / "anatomy.json")
    order = ["TP", "FN", "FP", "TN"]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    w = 0.36
    for j, (m, name, col) in enumerate([("gradcam", "Grad-CAM", BLUE), ("gradcam++", "Grad-CAM++", ORANGE)]):
        bo = an["by_method"][m]["by_outcome"]
        for i, o in enumerate(order):
            if o in bo:
                _bar_ci(ax, i + (j - 0.5) * w, bo[o]["energy_in_lungs"], col, name if i == 0 else None, w)
    ch = an["chance_energy_in_lungs"]["value"]
    ax.axhline(ch, color=INK, ls=":", lw=1.5, label=f"Uniform map (chance, {ch:.2f})")
    ax.set_xticks(range(4), ["True positive", "False negative", "False positive", "True negative"])
    ax.set(ylim=(0, 1), ylabel="Saliency mass inside lungs",
           title=f"Is the model looking at the lungs? (n = {an['n_images']} test images)")
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, 1.0))
    fig.savefig(out / "fig4_anatomy.png"); plt.close(fig)


def fig_shortcuts(audit: Path, out: Path):
    if not (audit / "shortcuts.json").exists():
        return
    s = _j(audit / "shortcuts.json")
    occ = s["occlusion"]
    labels = {"original": "Original image", "only_lungs": "Only lungs visible", "lungs_occluded": "Lungs occluded"}
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    for i, k in enumerate(["original", "only_lungs", "lungs_occluded"]):
        _bar_ci(ax, i, occ[k]["auroc"], [BLUE, AQUA, ORANGE][i], None, 0.6)
        ax.text(i, occ[k]["auroc"]["hi"] + 0.02, f"{occ[k]['auroc']['value']:.3f}", ha="center", fontsize=9, color=INK)
    ax.axhline(0.5, color=INK, ls=":", lw=1.5)
    ax.set_xticks(range(3), [labels[k] for k in ["original", "only_lungs", "lungs_occluded"]])
    ax.set(ylim=(0.3, 1.05), ylabel="Test AUROC (95% CI); dotted = chance", title="Lung-occlusion test")
    v = s["view"]
    ax = axes[1]
    names = ["Model,\nall films", "Model,\nAP films only", "Model,\nPA films only", "View alone\n(no image)"]
    vals = [v["model_auroc_overall"], v["model_auroc_within_view"].get("AP", np.nan),
            v["model_auroc_within_view"].get("PA", np.nan), v["auroc_label_from_view_only"]]
    cols = [BLUE, BLUE, BLUE, YELLOW]
    ax.bar(range(4), vals, 0.6, color=cols, edgecolor="white", linewidth=2)
    for i, val in enumerate(vals):
        ax.text(i, val + 0.02, f"{val:.3f}", ha="center", fontsize=9, color=INK)
    ax.axhline(0.5, color=INK, ls=":", lw=1.5)
    ax.set_xticks(range(4), names, fontsize=8)
    ax.set(ylim=(0.3, 1.05), ylabel="AUROC", title="View-position confound")
    fig.tight_layout(); fig.savefig(out / "fig5_shortcuts.png"); plt.close(fig)


def fig_sanity(audit: Path, data: Path, out: Path):
    if not (audit / "sanity.json").exists():
        return
    s = _j(audit / "sanity.json")
    layers = s["layers"]
    short = ["head", "norm5", "block4", "block3", "block2", "block1", "stem"][:len(layers)]
    fig = plt.figure(figsize=(9, 4.6))
    gs = fig.add_gridspec(2, len(layers) + 1, height_ratios=[1.6, 1], hspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    lo = [c[0] for c in s["spearman_ci"]]; hi = [c[1] for c in s["spearman_ci"]]
    x = np.arange(len(layers))
    ax.fill_between(x, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, s["spearman"], color=BLUE, lw=2, marker="o", ms=6, label="Spearman ρ vs. trained-model map")
    ax.plot(x, s["top10pct_overlap"], color=ORANGE, lw=2, marker="s", ms=6, label="Top-10% pixel overlap")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(x, [f"→ {n}" for n in short])
    ax.set(ylabel="Similarity", title=f"Cascading randomisation sanity check (n = {s['n_images']})",
           ylim=(min(-0.2, min(lo) - 0.05), 1.0))
    ax.legend(fontsize=8, loc="upper right")
    pid = s["ids"][0]
    gray = cv2.resize(cv2.imread(str(data / "images" / f"{pid}.png"), 0), (224, 224))
    maps = [np.load(audit / "sanity_reference.npy")[0]] + [np.load(audit / f"sanity_{l}.npy")[0] for l in layers]
    titles = ["trained"] + short
    for i, (mp, t) in enumerate(zip(maps, titles)):
        a = fig.add_subplot(gs[1, i]); a.imshow(overlay(gray, mp.astype(np.float32))); a.set_title(t, fontsize=8)
        a.axis("off")
    fig.savefig(out / "fig6_sanity.png"); plt.close(fig)


def fig_gallery(audit: Path, data: Path, out: Path, n: int = 5):
    per = pd.read_csv(audit / "per_image.csv")
    z = np.load(audit / "cams.npz", allow_pickle=True)
    idx = {p: i for i, p in enumerate(z["ids"])}
    boxes = load_boxes(data)
    cat = "gradcam/category"
    rows = [
        ("True positive, on target", per[(per.label == 1) & (per.pred == 1) & (per[cat] == "A_on_target")]),
        ("True positive, peak outside box", per[(per.label == 1) & (per.pred == 1) & (per[cat] != "A_on_target")]),
        ("Peak outside the lungs", per[per[cat] == "C_outside_lung"]),
        ("False positive", per[(per.label == 0) & (per.pred == 1)]),
        ("False negative", per[(per.label == 1) & (per.pred == 0)]),
    ]
    fig, axes = plt.subplots(len(rows), n, figsize=(2.0 * n, 2.25 * len(rows)))
    for r, (title, df) in enumerate(rows):
        df = df.sort_values("prob", ascending=title.startswith("False negative")).head(50)
        df = df.sample(min(n, len(df)), random_state=1) if len(df) else df
        for c in range(n):
            ax = axes[r, c]; ax.axis("off")
            if c >= len(df):
                continue
            row = df.iloc[c]
            gray = cv2.imread(str(data / "images" / f"{row.patientId}.png"), 0)
            img = overlay(gray, z["gradcam"][idx[row.patientId]].astype(np.float32))
            img = draw_boxes(img, boxes[boxes.patientId == row.patientId], 1.0)
            ax.imshow(img)
            ax.set_title(f"p={row.prob:.2f} · {row.view}", fontsize=7, color=MUTED)
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90, ha="right",
                        va="center", fontsize=8, color=INK)
    fig.suptitle("Grad-CAM on RSNA test images (white = radiologist box)", fontsize=10, y=0.995)
    fig.tight_layout(); fig.savefig(out / "fig7_gallery.png", dpi=130); plt.close(fig)


def fig_external_gallery(audit: Path, out: Path, ext_data: Path, n: int = 6):
    """Grad-CAM on the external (paediatric) images: internal vs external attention."""
    if not (audit / "external_per_image.csv").exists():
        return
    thr = _j(audit / "metrics.json")["threshold_from_val"]
    e = pd.read_csv(audit / "external_per_image.csv")
    z = np.load(audit / "external_cams.npz", allow_pickle=True)
    idx = {p: i for i, p in enumerate(z["ids"])}
    rows = [("External true positive", e[(e.label == 1) & (e.prob >= thr)]),
            ("External false negative", e[(e.label == 1) & (e.prob < thr)])]
    fig, axes = plt.subplots(2, n, figsize=(2.0 * n, 4.6))
    for r, (title, df) in enumerate(rows):
        df = df.sample(min(n, len(df)), random_state=2)
        for c in range(n):
            ax = axes[r, c]; ax.axis("off")
            if c >= len(df):
                continue
            row = df.iloc[c]
            gray = cv2.resize(cv2.imread(str(ext_data / "images" / f"{row.patientId}.png"), 0), (224, 224))
            cam = cv2.resize(z["gradcam"][idx[row.patientId]].astype(np.float32), (224, 224))
            ax.imshow(overlay(gray, cam))
            ax.set_title(f"p={row.prob:.2f} · lungs {row.energy_in_lungs:.0%}", fontsize=7, color=MUTED)
        axes[r, 0].text(-0.08, 0.5, title, transform=axes[r, 0].transAxes, rotation=90, ha="right",
                        va="center", fontsize=8, color=INK)
    fig.suptitle("Grad-CAM under domain shift: Kermany paediatric test set", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "fig8_external_gallery.png", dpi=130); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--external-data", default="data/kermany256")
    a = ap.parse_args()
    audit, data = Path(a.audit), Path(a.data)
    out = audit / "figures"; out.mkdir(exist_ok=True)
    fig_roc(audit, out); fig_calibration(audit, out); fig_localisation(audit, out); fig_anatomy(audit, out)
    fig_shortcuts(audit, out); fig_sanity(audit, data, out); fig_gallery(audit, data, out)
    fig_external_gallery(audit, out, Path(a.external_data))
    print("figures in", out)


if __name__ == "__main__":
    main()
