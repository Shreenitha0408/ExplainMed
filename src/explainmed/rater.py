"""Blinded manual-review sheet and inter-rater agreement.

Build a self-contained HTML rating sheet (no server needed; open it in a browser):

    python -m explainmed.rater build --audit reports/densenet121 --data data/rsna256 --n-per-outcome 50

Each rater opens the HTML file, rates every case against the rubric, and clicks
"Download CSV". Raters see the radiograph and its Grad-CAM overlay only, never
the label, model probability or radiologist box, so that their judgement of
the attention map is not anchored by the outcome.

Compute agreement between two raters, and between each rater and the automatic
category from the audit:

    python -m explainmed.rater agree --audit reports/densenet121 rater1.csv rater2.csv
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .explain import overlay

RUBRIC = {
    "A": "Plausible: attention concentrated on lung parenchyma with a visible opacity / abnormality",
    "B": "Partly plausible: inside the lung fields but not on any visible abnormality",
    "C": "Implausible: dominant attention outside the lungs (text/laterality marker, border, "
         "device, tube, shoulder, abdomen)",
    "D": "Uninformative: diffuse or scattered, no clear focus",
}
SUSPICIOUS_FEATURES = ["text / laterality marker", "image border / collimation", "tube / line / device",
                       "shoulder / soft tissue", "abdomen / below diaphragm", "heart / mediastinum"]


def _b64(img_rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


def build(a) -> None:
    audit, data = Path(a.audit), Path(a.data)
    per = pd.read_csv(audit / "per_image.csv")
    per["outcome"] = np.select([(per.label == 1) & (per.pred == 1), (per.label == 0) & (per.pred == 1),
                                (per.label == 1) & (per.pred == 0)], ["TP", "FP", "FN"], "TN")
    sample = pd.concat([g.sample(min(a.n_per_outcome, len(g)), random_state=a.seed)
                        for _, g in per.groupby("outcome")])
    sample = sample.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    sample["case"] = [f"case_{i:03d}" for i in range(len(sample))]
    sample[["case", "patientId", "outcome", "label", "prob", "gradcam/category"]].to_csv(
        audit / "rater_key.csv", index=False)  # the answer key; do NOT give this to raters

    z = np.load(audit / "cams.npz", allow_pickle=True)
    idx = {p: i for i, p in enumerate(z["ids"])}
    cases = []
    for r in sample.itertuples():
        gray = cv2.resize(cv2.imread(str(data / "images" / f"{r.patientId}.png"), 0), (320, 320))
        ov = overlay(gray, z["gradcam"][idx[r.patientId]].astype(np.float32))
        cases.append({"case": r.case, "raw": _b64(np.repeat(gray[:, :, None], 3, 2)), "cam": _b64(ov)})

    html = (Path(__file__).parent / "rater_template.html").read_text()
    html = (html.replace("__CASES__", json.dumps(cases))
                .replace("__RUBRIC__", json.dumps(RUBRIC))
                .replace("__FEATURES__", json.dumps(SUSPICIOUS_FEATURES)))
    (audit / "rating_sheet.html").write_text(html)
    print(f"{len(cases)} cases → {audit / 'rating_sheet.html'} (key: rater_key.csv)")


def _auto_to_rubric(cat: str) -> str:
    return {"A_on_target": "A", "B_in_lung": "B", "C_outside_lung": "C"}.get(cat, "D")


def agree(a) -> None:
    audit = Path(a.audit)
    key = pd.read_csv(audit / "rater_key.csv")
    raters = [pd.read_csv(f)[["case", "rating"]].rename(columns={"rating": f"r{i}"})
              for i, f in enumerate(a.csvs, 1)]
    df = key
    for r in raters:
        df = df.merge(r, on="case")
    df["auto"] = df["gradcam/category"].map(_auto_to_rubric)
    res = {"n_cases": int(len(df)), "rubric": RUBRIC, "rating_distribution": {}, "by_outcome": {}}
    cols = [c for c in df.columns if c.startswith("r") and c[1:].isdigit()]
    for c in cols:
        res["rating_distribution"][c] = df[c].value_counts(normalize=True).sort_index().to_dict()
        res["by_outcome"][c] = (df.groupby("outcome")[c].value_counts(normalize=True)
                                .unstack(fill_value=0).round(3).to_dict(orient="index"))
        res[f"kappa_{c}_vs_auto(collapsed_A+B_vs_C)"] = float(cohen_kappa_score(
            df[c].isin(["C"]), df["auto"].isin(["C"])))
    if len(cols) >= 2:
        res["cohen_kappa_r1_r2"] = float(cohen_kappa_score(df.r1, df.r2))
        res["percent_agreement_r1_r2"] = float((df.r1 == df.r2).mean())
        res["confusion_r1_r2"] = confusion_matrix(df.r1, df.r2, labels=list(RUBRIC)).tolist()
        consensus = df[df.r1 == df.r2]
        res["consensus_rates"] = consensus.r1.value_counts(normalize=True).sort_index().to_dict()
        res["clinically_implausible_rate(C, consensus)"] = float((consensus.r1 == "C").mean())
    (audit / "manual_review.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if "kappa" in k or "rate" in k}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--audit", required=True); b.add_argument("--data", required=True)
    b.add_argument("--n-per-outcome", type=int, default=50); b.add_argument("--seed", type=int, default=0)
    g = sub.add_parser("agree"); g.add_argument("--audit", required=True); g.add_argument("csvs", nargs="+")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else agree(a)


if __name__ == "__main__":
    main()
