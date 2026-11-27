#!/usr/bin/env bash
# Full pipeline, from raw RSNA DICOMs to figures. Usage:
#   bash scripts/run_all.sh /path/to/rsna-pneumonia-detection-challenge
# On a CPU-only machine pass LUNG_MAX=1500 to cap the lung-segmentation subset.
set -euo pipefail
RSNA_DIR=${1:?path to the extracted RSNA competition folder}
LUNG_MAX=${LUNG_MAX:-0}
CKPT=runs/densenet121/best.pt
OUT=reports/densenet121

python scripts/prepare_rsna.py --rsna-dir "$RSNA_DIR" --out data/rsna256
python scripts/prepare_kermany.py --out data/kermany256
python -m explainmed.train --config configs/densenet121.yaml
python -m explainmed.audit --ckpt $CKPT --out $OUT --lung-max "$LUNG_MAX"
python -m explainmed.shortcuts --ckpt $CKPT --audit $OUT
python -m explainmed.sanity --ckpt $CKPT --audit $OUT
python -m explainmed.external --ckpt $CKPT --audit $OUT --data data/kermany256
python -m explainmed.figures --audit $OUT --data data/rsna256
python -m explainmed.rater build --audit $OUT --data data/rsna256 --n-per-outcome 50
