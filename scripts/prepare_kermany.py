"""Export the Kermany et al. (2018) paediatric chest X-ray *test* split as an external test set.

Source: Hugging Face dataset `hf-vision/chest-xray-pneumonia` (CC BY 4.0), a
mirror of Mendeley Data doi:10.17632/rscbjbr9sj.2.

    python scripts/prepare_kermany.py --out data/kermany256
"""
from __future__ import annotations

import argparse
import io
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

URL = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/main/data/test-00000-of-00001.parquet"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args()
    out = Path(a.out); (out / "images").mkdir(parents=True, exist_ok=True)
    pq = out / "test.parquet"
    if not pq.exists():
        urllib.request.urlretrieve(URL, pq)
    df = pd.read_parquet(pq)
    rows = []
    for i, r in df.iterrows():
        img = np.array(Image.open(io.BytesIO(r["image"]["bytes"])).convert("L"))
        img = cv2.resize(img, (a.size, a.size), interpolation=cv2.INTER_AREA)  # squash, like RSNA's square films
        pid = f"kermany_{i:04d}"
        cv2.imwrite(str(out / "images" / f"{pid}.png"), img)
        rows.append({"patientId": pid, "label": int(r["label"])})
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    pq.unlink()
    print(meta.label.value_counts().to_dict())


if __name__ == "__main__":
    main()
