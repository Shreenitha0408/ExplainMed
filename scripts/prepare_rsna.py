"""Convert the RSNA Pneumonia Detection Challenge DICOMs into a training-ready dataset.

Outputs (under --out):
    images/<patientId>.png   8-bit grayscale, resized to --size x --size
    metadata.csv             one row per image: label, split, view, sex, age
    boxes.csv                one row per radiologist box, rescaled to --size

RSNA has exactly one image per patient, so a split on patientId is a
patient-level split (no patient leakage between train / val / test).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom
from sklearn.model_selection import train_test_split

ORIG_SIZE = 1024


def _convert(args: tuple[str, str, str, int]) -> dict:
    pid, dcm_dir, img_dir, size = args
    ds = pydicom.dcmread(Path(dcm_dir) / f"{pid}.dcm")
    img = ds.pixel_array.astype(np.float32)
    img = (img - img.min()) / max(img.max() - img.min(), 1e-6) * 255.0
    img = cv2.resize(img.astype(np.uint8), (size, size), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(Path(img_dir) / f"{pid}.png"), img)
    age = ds.get("PatientAge", None)
    return {
        "patientId": pid,
        "view": str(ds.get("ViewPosition", "NA")),
        "sex": str(ds.get("PatientSex", "NA")),
        "age": int(age) if age not in (None, "") else -1,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rsna-dir", required=True, help="folder with stage_2_train_images/ and the CSVs")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    rsna, out = Path(a.rsna_dir), Path(a.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    labels = pd.read_csv(rsna / "stage_2_train_labels.csv")
    classes = pd.read_csv(rsna / "stage_2_detailed_class_info.csv").drop_duplicates("patientId")

    per_img = labels.groupby("patientId", as_index=False)["Target"].max().rename(columns={"Target": "label"})
    per_img = per_img.merge(classes, on="patientId")

    # 70 / 15 / 15 stratified split on the binary label
    train, rest = train_test_split(per_img, test_size=0.30, stratify=per_img["label"], random_state=a.seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=a.seed)
    split = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])

    jobs = [(pid, str(rsna / "stage_2_train_images"), str(img_dir), a.size) for pid in split["patientId"]]
    with ProcessPoolExecutor(a.workers) as ex:
        meta = pd.DataFrame(list(ex.map(_convert, jobs, chunksize=64)))
    split.merge(meta, on="patientId").to_csv(out / "metadata.csv", index=False)

    boxes = labels.dropna(subset=["x"]).copy()
    s = a.size / ORIG_SIZE
    for c in ("x", "y", "width", "height"):
        boxes[c] = boxes[c] * s
    boxes[["patientId", "x", "y", "width", "height"]].to_csv(out / "boxes.csv", index=False)

    print(split.groupby(["split", "label"]).size().unstack())
    print(f"{len(boxes)} boxes on {boxes.patientId.nunique()} positive images")


if __name__ == "__main__":
    main()
