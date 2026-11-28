"""Interactive demo: upload a chest X-ray → pneumonia probability, Grad-CAM, and lung-attention share.

    pip install -e ".[app]"
    python app/app.py --ckpt runs/densenet121/best.pt

Research prototype only, not a medical device.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

from explainmed.data import build_transform
from explainmed.explain import Explainer, overlay
from explainmed.lungs import load_segmenter, lung_masks
from explainmed.metrics import energy_in_region
from explainmed.model import load_checkpoint

DISCLAIMER = ("**Research prototype, not a medical device.** Trained on adult chest radiographs from "
              "the RSNA Pneumonia Detection Challenge. Do not use it for clinical decisions.")


def make_demo(ckpt: str, threshold: float | None):
    model, cfg = load_checkpoint(ckpt)
    explainer = Explainer(model, cfg["arch"])
    seg = load_segmenter()
    tf = build_transform(cfg["img_size"], train=False)

    def run(img: np.ndarray):
        if img is None:
            return None, None, ""
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
        x = tf(torch.from_numpy(gray).unsqueeze(0).expand(3, -1, -1).contiguous()).unsqueeze(0)
        with torch.no_grad():
            p = torch.sigmoid(model(x)).item()
        cam = explainer(x)[0]
        lung = lung_masks(seg, [gray], cfg["img_size"])[0]
        e = energy_in_region(cam, lung)
        lung_vis = cv2.cvtColor(cv2.resize(gray, (cfg["img_size"],) * 2), cv2.COLOR_GRAY2RGB)
        cnts, _ = cv2.findContours(lung.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ov = overlay(cv2.resize(gray, (cfg["img_size"],) * 2), cam)
        cv2.drawContours(ov, cnts, -1, (255, 255, 255), 1)
        cv2.drawContours(lung_vis, cnts, -1, (0, 200, 120), 2)
        verdict = ""
        if threshold is not None:
            verdict = f" → **{'pneumonia suspected' if p >= threshold else 'no pneumonia flagged'}** (threshold {threshold:.2f})"
        flag = "" if e >= 0.5 else "\n\n⚠️ Most of the model's attention is *outside* the lung fields, so treat this prediction with suspicion."
        text = (f"**P(pneumonia) = {p:.3f}**{verdict}\n\n"
                f"Share of Grad-CAM attention inside the segmented lungs: **{e:.0%}** "
                f"(lungs cover {lung.mean():.0%} of the image){flag}")
        return ov, lung_vis, text

    with gr.Blocks(title="ExplainMed") as demo:
        gr.Markdown("# ExplainMed\nPneumonia classifier with Grad-CAM and an anatomical plausibility check.\n\n" + DISCLAIMER)
        with gr.Row():
            inp = gr.Image(label="Chest X-ray (frontal)", image_mode="L", type="numpy")
            out_cam = gr.Image(label="Grad-CAM (white outline = lungs)")
            out_lung = gr.Image(label="Lung segmentation")
        txt = gr.Markdown()
        gr.Button("Analyse", variant="primary").click(run, inp, [out_cam, out_lung, txt])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/densenet121/best.pt")
    ap.add_argument("--metrics", default="reports/densenet121/metrics.json",
                    help="read the validation-chosen threshold from here if present")
    ap.add_argument("--share", action="store_true", help="create a temporary public link (e.g. on Colab)")
    a = ap.parse_args()
    thr = json.loads(Path(a.metrics).read_text())["threshold_from_val"] if Path(a.metrics).exists() else None
    make_demo(a.ckpt, thr).launch(share=a.share)
