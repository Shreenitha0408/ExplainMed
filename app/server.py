"""ExplainMed Viewer: a FastAPI backend and a single-page clinical-style frontend.

    pip install -e ".[app]"
    python app/server.py --ckpt runs/densenet121/best.pt

Then open http://127.0.0.1:8000 (opened automatically unless --no-browser).
Research prototype only, not a medical device.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import threading
import time
import webbrowser
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from explainmed.data import build_transform
from explainmed.explain import Explainer
from explainmed.lungs import load_segmenter, lung_masks
from explainmed.metrics import energy_in_region
from explainmed.model import load_checkpoint

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
DISPLAY_LONG_SIDE = 900


# --------------------------------------------------------------------------- #
# Image decoding
# --------------------------------------------------------------------------- #

def decode_upload(raw: bytes, filename: str) -> tuple[np.ndarray, dict]:
    """Return an 8-bit grayscale image and any acquisition metadata we can read."""
    meta: dict = {"source": "image"}
    name = filename.lower()
    is_dicom = name.endswith((".dcm", ".dicom")) or raw[128:132] == b"DICM"
    if is_dicom:
        import pydicom

        ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        img = ds.pixel_array.astype(np.float32)
        if str(ds.get("PhotometricInterpretation", "")).upper() == "MONOCHROME1":
            img = img.max() - img
        lo, hi = np.percentile(img, [0.5, 99.5])
        img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255
        meta = {
            "source": "dicom",
            "view": str(ds.get("ViewPosition", "") or "") or None,
            "sex": str(ds.get("PatientSex", "") or "") or None,
            "age": str(ds.get("PatientAge", "") or "") or None,
            "modality": str(ds.get("Modality", "") or "") or None,
        }
        return img.astype(np.uint8), meta
    arr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Unsupported file. Upload a PNG, JPG or DICOM chest radiograph.")
    return img, meta


def png_b64(img: np.ndarray) -> str:
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
    elif img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def jpg_b64(gray: np.ndarray, q: int = 90) -> str:
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def heat_rgba(cam: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Turbo-coloured heatmap whose opacity follows saliency, so cold regions stay transparent."""
    w, h = size
    c = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    rgb = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1]
    alpha = (np.power(c, 0.9) * 235).astype(np.uint8)
    alpha[c < 0.08] = 0
    return np.dstack([rgb, alpha])


def outline_rgba(mask: np.ndarray, size: tuple[int, int], color=(52, 211, 153)) -> np.ndarray:
    w, h = size
    # smooth the 224-px mask before upsampling so the outline is not pixelated
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.6)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_CUBIC)
    m = cv2.GaussianBlur(m, (0, 0), max(w, h) / 220) > 0.5
    out = np.zeros((h, w, 4), np.uint8)
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if cv2.contourArea(c) > 0.005 * w * h]
    cv2.drawContours(out, cnts, -1, (*color, 255), max(2, w // 300), lineType=cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# Model service
# --------------------------------------------------------------------------- #

class Analyzer:
    def __init__(self, ckpt: str, reports: Path):
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.model, self.cfg = load_checkpoint(ckpt)
        self.size = self.cfg["img_size"]
        self.tf = build_transform(self.size, train=False)
        self.explainers = {m: Explainer(self.model, self.cfg["arch"], m) for m in ("gradcam", "gradcam++")}
        self.seg = load_segmenter()
        self.lock = threading.Lock()
        self.card = self._model_card(reports, ckpt)
        self.threshold = self.card.get("threshold", 0.5)
        # warm-up so the first real request is not slowed by lazy initialisation
        self.analyze(np.full((512, 512), 128, np.uint8), {"source": "warmup"})

    @staticmethod
    def _read(p: Path):
        return json.loads(p.read_text()) if p.exists() else None

    def _model_card(self, reports: Path, ckpt: str) -> dict:
        m, ext, loc = (self._read(reports / f) for f in ("metrics.json", "external.json", "localisation.json"))
        sh = self._read(reports / "shortcuts.json")
        card = {"name": "ExplainMed", "version": "0.1.0", "architecture": "DenseNet-121",
                "input": f"{self.size}×{self.size} grayscale (3-channel)",
                "training_data": "RSNA Pneumonia Detection Challenge (adult, 26,684 radiographs)",
                "checkpoint": Path(ckpt).name}
        if m:
            t = m["test"]
            card.update({
                "threshold": m["threshold_from_val"],
                "test": {k: t[k] for k in ("auroc", "sensitivity", "specificity", "auprc")},
                "n_test": t["counts"]["n"],
                "by_view": {v: {k: m["subgroups"][f"view={v}"][k] for k in ("sensitivity", "specificity", "auroc", "n")}
                            for v in ("AP", "PA") if f"view={v}" in m["subgroups"]},
            })
        if ext:
            card["external"] = {"dataset": "Kermany 2018 (paediatric)", "auroc": ext["metrics"]["auroc"],
                                "sensitivity": ext["metrics"]["sensitivity"]}
        if loc:
            g = loc["methods"]["gradcam"]["true_positives"]
            card["localisation"] = {"pointing_game_tp": g["gradcam/pointing_game"]["value"]}
        if sh:
            card["lungs_occluded_auroc"] = sh["occlusion"]["lungs_occluded"]["auroc"]["value"]
        return card

    def analyze(self, gray: np.ndarray, meta: dict) -> dict:
        t0 = time.perf_counter()
        h0, w0 = gray.shape
        s = DISPLAY_LONG_SIDE / max(h0, w0)
        disp_size = (int(round(w0 * s)), int(round(h0 * s)))
        display = cv2.resize(gray, disp_size, interpolation=cv2.INTER_AREA)
        sq = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)  # same preprocessing as training
        x = self.tf(torch.from_numpy(sq).unsqueeze(0).expand(3, -1, -1).contiguous()).unsqueeze(0)

        with self.lock:
            with torch.no_grad():
                prob = torch.sigmoid(self.model(x)).item()
            t_cls = time.perf_counter()
            cams = {m: e(x)[0] for m, e in self.explainers.items()}
            t_cam = time.perf_counter()
            lung = lung_masks(self.seg, [sq], self.size)[0]
            t_seg = time.perf_counter()

        stats = {}
        for m, cam in cams.items():
            peak = np.unravel_index(int(np.argmax(cam)), cam.shape)
            stats[m] = {
                "energy_in_lungs": None if cam.sum() == 0 else float(energy_in_region(cam, lung)),
                "peak_in_lungs": bool(lung[peak]),
                "peak_xy": [float((peak[1] + 0.5) / cam.shape[1]), float((peak[0] + 0.5) / cam.shape[0])],
                "empty": bool(cam.max() - cam.min() < 1e-6),
            }
        thr = self.threshold
        positive = prob >= thr
        g = stats["gradcam"]
        if not positive:
            plaus = {"level": "info", "title": "No pneumonia flagged",
                     "detail": "For a negative prediction the map shows only weak evidence for pneumonia, "
                               "so low in-lung attention is expected and is not a reliability signal."}
        elif g["energy_in_lungs"] is not None and g["energy_in_lungs"] >= 0.5 and g["peak_in_lungs"]:
            plaus = {"level": "ok", "title": "Attention anatomically plausible",
                     "detail": "The strongest evidence lies inside the segmented lung fields."}
        else:
            plaus = {"level": "warn", "title": "Attention largely outside the lungs",
                     "detail": "The model's evidence is concentrated outside the lung fields (e.g. markers, borders, "
                               "devices). Treat this positive prediction with caution."}

        view = (meta.get("view") or "").upper() or None
        return {
            "probability": prob, "threshold": thr, "positive": positive,
            "margin": prob - thr,
            "lung_area": float(lung.mean()),
            "saliency": stats,
            "plausibility": plaus,
            "meta": {**meta, "view": view, "width": w0, "height": h0},
            "images": {
                "base": jpg_b64(display),
                "gradcam": png_b64(heat_rgba(cams["gradcam"], disp_size)),
                "gradcampp": png_b64(heat_rgba(cams["gradcam++"], disp_size)),
                "lungs": png_b64(outline_rgba(lung, disp_size)),
            },
            "timing_ms": {"classify": round((t_cls - t0) * 1000), "explain": round((t_cam - t_cls) * 1000),
                          "segment": round((t_seg - t_cam) * 1000), "total": round((time.perf_counter() - t0) * 1000)},
        }


def create_app(analyzer: Analyzer) -> FastAPI:
    app = FastAPI(title="ExplainMed Viewer", docs_url="/api/docs")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/info")
    def info():
        return analyzer.card

    @app.get("/api/samples")
    def samples():
        f = STATIC / "samples" / "samples.json"
        return json.loads(f.read_text()) if f.exists() else []

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...)):
        raw = await file.read()
        if len(raw) > 60 * 1024 * 1024:
            raise HTTPException(413, "File too large (max 60 MB).")
        try:
            gray, meta = decode_upload(raw, file.filename or "")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, str(e)) from e
        if min(gray.shape) < 64:
            raise HTTPException(400, "Image is too small to analyse.")
        res = analyzer.analyze(gray, meta)
        res["filename"] = file.filename
        return JSONResponse(res)

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/densenet121/best.pt")
    ap.add_argument("--reports", default="reports/densenet121")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if not Path(a.ckpt).exists():
        raise SystemExit(f"Checkpoint not found: {a.ckpt}\nPut best.pt there or pass --ckpt PATH.")
    print("Loading model and lung segmenter (first run downloads ~300 MB)...")
    analyzer = Analyzer(a.ckpt, Path(a.reports))
    url = f"http://{a.host}:{a.port}"
    print(f"\n  ExplainMed Viewer ready → {url}\n")
    if not a.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    import uvicorn

    uvicorn.run(create_app(analyzer), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
