# ExplainMed

**An explainability audit of a chest X-ray pneumonia classifier.** ExplainMed asks whether the model is right *for the right reasons*, not only whether it is right.

[![tests](https://github.com/Shreenitha0408/ExplainMed/actions/workflows/tests.yml/badge.svg)](https://github.com/Shreenitha0408/ExplainMed/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Medical image classifiers are usually reported with one number, such as AUROC. That number cannot tell you whether the model learned pathology, or learned a hospital's laterality markers, the patient's position on the film, or the edge of the image. ExplainMed trains a DenseNet-121 pneumonia classifier on the RSNA Pneumonia Detection Challenge data. It then audits the model's Grad-CAM explanations against four independent references:

| Reference | Question it answers |
|---|---|
| **Radiologist bounding boxes** (9,555 boxes) | Does the attention land on the annotated opacity? |
| **Automatic lung segmentation** (pretrained PSPNet) | Does the attention land on the lungs at all? |
| **Causal occlusion and confound probes** | Does the *decision* actually depend on the lungs? Does the model encode how the film was taken? |
| **Weight-randomisation sanity check** | Is Grad-CAM faithful to this model, or would it draw the same picture for any network? |

It also tests the model unchanged on an **external paediatric dataset** from a different hospital and country.

<p align="center"><img src="reports/densenet121/figures/fig7_gallery.png" width="760" alt="Grad-CAM gallery: on-target true positives, off-target attention, false positives, false negatives"></p>

---

## Key findings

All numbers are on a held-out test split of **4,003 images (902 positive)**, with 95% bootstrap confidence intervals. The decision threshold is fixed on the validation split.

1. **The classifier is competitive.** Test AUROC is **0.881** [0.869, 0.893], with sensitivity 0.813 and specificity 0.778. Almost all false positives (676 of 688, 98%) are films that radiologists labelled *abnormal but not pneumonia*. Truly normal films are flagged only 0.9% of the time. So the model's errors are mostly clinically sensible confusions, not random noise.

2. **For correct positive predictions, attention is usually right.** The Grad-CAM peak falls inside a radiologist box in **82.4%** of true positives, and inside the lungs in **96.5%**. It also beats a strong *dataset-prior* baseline (the average location of pneumonia in training data): a pointing-game score of 72.4% vs 60.8%, and energy in the box of 0.367 vs 0.317, against 0.129 for a uniform map.

3. **Grad-CAM localises no better than a fixed prior at pixel level.** Its IoU with the boxes is **0.268**, below the dataset-prior map's **0.296**. A 7×7 feature map is too coarse to outline a lesion. It is useful for "where to look", not for segmentation.

4. **The model uses information outside the lungs.** If the lungs are blanked out, the model still scores **AUROC 0.685** [0.659, 0.712], well above chance. Keeping *only* the lungs preserves nearly all performance (0.872). The lungs carry the main signal, but they are not the only one.

5. **The model has learned how the film was taken.** Portable antero-posterior (AP) films are a strong confounder: pneumonia prevalence is 38.7% on AP films vs 8.8% on PA films, and view alone predicts the label with AUROC 0.712. The model's score separates AP from PA films with **AUROC 0.837**, and still 0.795 among patients *without* pneumonia. Within a single view, AUROC drops to 0.826 (AP) and 0.857 (PA). The fixed threshold behaves very differently by view: specificity is **0.546 on AP films vs 0.910 on PA films**.

6. **Under domain shift, both performance and explanations degrade.** On 624 paediatric X-rays from Guangzhou (Kermany et al., 2018), the ranking still works (AUROC **0.838**), but the RSNA operating point collapses: sensitivity is **0.223** and ECE is 0.359. Attention also leaves the anatomy. For external true positives, the Grad-CAM peak is inside the lungs in only **52%** of cases (vs 96.5% internally), and the figure below shows it often sits on the burned-in **"R" laterality marker**. This is exactly the shortcut behaviour described by Zech et al. (2018) and DeGrave et al. (2021).

7. **The explanation method passes its sanity check.** Randomising only the classifier head already lowers the map's similarity to the trained-model map (Spearman ρ = 0.34), and deeper randomisation brings it to ≤ 0. So the maps depend on learned weights, not only on image edges (Adebayo et al., 2018).

<p align="center"><img src="reports/densenet121/figures/fig8_external_gallery.png" width="760" alt="Grad-CAM on external paediatric images often highlights the R marker"></p>

| | |
|---|---|
| <img src="reports/densenet121/figures/fig3_localisation.png" alt="Localisation vs baselines"> | <img src="reports/densenet121/figures/fig5_shortcuts.png" alt="Lung occlusion and view confound"> |
| <img src="reports/densenet121/figures/fig4_anatomy.png" alt="Saliency inside lungs by outcome"> | <img src="reports/densenet121/figures/fig6_sanity.png" alt="Randomisation sanity check"> |
| <img src="reports/densenet121/figures/fig1_roc.png" alt="ROC internal and external" width="380"> | <img src="reports/densenet121/figures/fig2_calibration.png" alt="Calibration" width="360"> |

The full write-up, with methods, all tables and limitations, is in **[docs/REPORT.md](docs/REPORT.md)**.

---

## Repository layout

```
configs/densenet121.yaml     experiment configuration
scripts/prepare_rsna.py      DICOM → 256 px PNG, stratified 70/15/15 split, rescaled boxes
scripts/prepare_kermany.py   external test set (Kermany 2018, CC BY 4.0)
scripts/run_all.sh           the whole pipeline, end to end
src/explainmed/
  train.py                   training (class-weighted BCE, AdamW, cosine LR, resumable)
  audit.py                   metrics + bootstrap CIs + subgroups, Grad-CAM/Grad-CAM++, box & lung analysis
  metrics.py                 pointing game, energy-in-region, IoU, ECE, bootstrap
  lungs.py                   lung masks from torchxrayvision's PSPNet
  shortcuts.py               lung-occlusion test, view-position confound
  sanity.py                  cascading model-randomisation test
  external.py                external validation + attention under shift
  figures.py                 all figures in reports/
  rater.py                   blinded HTML rating sheet + Cohen's κ for manual review
app/server.py + app/static/  ExplainMed Viewer: FastAPI backend + clinical-style web frontend
app/app.py                   minimal Gradio demo
notebooks/kaggle_gpu.ipynb   one-click full GPU reproduction on Kaggle
reports/densenet121/         metrics JSONs and figures for the reported run
tests/                       unit tests for the metrics (run in CI)
```

## How to run it

You can run ExplainMed in three ways, from fastest to most complete.

### Option A: the ExplainMed Viewer (about 5 minutes, any laptop, no GPU)

<p align="center"><img src="docs/viewer.png" width="900" alt="ExplainMed Viewer: a correct pneumonia prediction whose evidence lies outside the lungs is flagged for caution"></p>

The Viewer is a clinical-style web app. It has:

- **Input:** drag-and-drop DICOM, PNG or JPG files. Acquisition view, sex and age are read from DICOM headers.
- **Image tools:** Grad-CAM and Grad-CAM++ overlays, lung outline, peak-evidence marker, window and invert controls, zoom and pan.
- **An *Explanation quality* check:** whether the evidence lies inside the lungs, relative to chance.
- **View-specific operating characteristics** taken from the audit (AP vs PA).
- **Validated performance** with confidence intervals, and a model card.
- **Outputs:** a session worklist, a printable A4 report and PNG export.

> **Use Python 3.11 or 3.12.** Brand-new Python releases often have no pre-built wheels yet for dependencies such as scikit-image. pip then tries to compile them from source, which fails on most Windows machines.

```bash
git clone https://github.com/Shreenitha0408/ExplainMed.git
cd ExplainMed
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[app]"
mkdir -p runs/densenet121        # put best.pt in this folder
python app/server.py --ckpt runs/densenet121/best.pt
```

Your browser opens at http://127.0.0.1:8000. Try the three built-in sample cases or drop your own radiograph. The first start downloads the ImageNet weights and the lung segmenter (about 300 MB). Keyboard shortcuts: `1`/`2`/`3` switch the overlay, `L` toggles the lungs, `P` the peak marker, `I` invert, `+`/`−`/`0` zoom. The API is documented at `/api/docs`.

The simpler Gradio demo is still available: `python app/app.py --ckpt runs/densenet121/best.pt` (add `--share` on Colab).

### Option B: the full pipeline on Kaggle (recommended, free GPU, nothing to install)

1. Sign in at kaggle.com and open the [RSNA Pneumonia Detection Challenge](https://www.kaggle.com/competitions/rsna-pneumonia-detection-challenge) page. Click **Join competition / I understand and accept** so you are allowed to use the data.
2. **Create → New Notebook**, then **File → Import Notebook** and upload `notebooks/kaggle_gpu.ipynb` from this repo.
3. In the right-hand panel:
   - **Add Input** → search "rsna-pneumonia-detection-challenge" → add it.
   - **Settings → Accelerator → GPU** (P100 or T4).
   - **Settings → Internet → On**. Phone verification is needed once.
4. **Run All.** It takes about 1.5–2 hours and produces every metric, every figure and the 200-case rating sheet.
5. Download the results from the **Output** panel: the `reports/densenet121_gpu/` folder and `runs/densenet121_gpu/best.pt`.

### Option C: the full pipeline on your own machine

This needs about 10 GB of disk; an NVIDIA GPU is strongly recommended. On a CPU the full run takes about 3–4 hours.

```bash
pip install -e ".[dev,app]"
pip install kaggle                     # then put your Kaggle API token in ~/.kaggle/kaggle.json
kaggle competitions download -c rsna-pneumonia-detection-challenge
unzip -q rsna-pneumonia-detection-challenge.zip -d rsna
bash scripts/run_all.sh rsna           # on CPU: LUNG_MAX=1500 bash scripts/run_all.sh rsna
pytest -q                              # unit tests
```

On **Windows PowerShell**, use `.\scripts\run_all.ps1 -RsnaDir .\rsna` (add `-LungMax 1500` on a CPU) instead of `bash scripts/run_all.sh`.

The pipeline runs these steps in order. Each one can also be run on its own, as listed in `scripts/run_all.sh`:

| Step | Command | Output |
|---|---|---|
| 1 | `scripts/prepare_rsna.py`, `scripts/prepare_kermany.py` | `data/` |
| 2 | `python -m explainmed.train` | `runs/densenet121/best.pt` |
| 3 | `python -m explainmed.audit` | `metrics.json`, `localisation.json`, `anatomy.json` |
| 4 | `python -m explainmed.shortcuts` | `shortcuts.json` |
| 5 | `python -m explainmed.sanity` | `sanity.json` |
| 6 | `python -m explainmed.external` | `external.json` |
| 7 | `python -m explainmed.figures` | `figures/*.png` |
| 8 | `python -m explainmed.rater build` | `rating_sheet.html` |

## How the reported run was produced

The results above come from a **CPU-only run** (4 cores):

- **Model:** DenseNet-121 (ImageNet weights) at 224 px. The stem and first two dense blocks were frozen (partial fine-tuning).
- **Training:** 5 epochs, batch size 32, learning rate 3e-4 with a cosine schedule, positive-class weight 3.44.
- **Checkpoint:** chosen by validation AUROC (best at epoch 1, 0.879; later epochs over-fit slightly).
- **Lung analysis:** run on 1,500 test images (all 902 positives plus 598 random negatives; 2 images with an all-zero Grad-CAM map are excluded from the energy ratios). Everything else uses the full test split.

A GPU run with full fine-tuning should do somewhat better on raw performance. The audit methodology does not change.

## Manual plausibility review (next step)

`python -m explainmed.rater build` creates a **blinded rating sheet**: 200 cases, 50 each of TP, FP, FN and TN. Raters see the radiograph and its Grad-CAM, but never the label, the model's probability or the box. Each case is rated with this rubric:

- **A.** Plausible
- **B.** In the lungs but off-target
- **C.** Outside the lungs (marker, border, device, …)
- **D.** Diffuse

After two raters have completed the sheet, run:

```bash
python -m explainmed.rater agree --audit reports/densenet121 ratings_r1.csv ratings_r2.csv
```

This reports Cohen's κ, the consensus rate of clinically implausible maps, and agreement with the automatic categories. The tooling is complete. **The ratings themselves have not been collected yet.**

## Limitations

- **Boxes are a proxy.** Radiologist boxes stand in for clinical ground truth; they mark opacities, not every finding a reader uses.
- **Segmentation errors.** The lung segmenter can miss densely consolidated lungs. Some "outside the lungs" flags on true positives are segmentation failures, not shortcuts (see the report). The anatomy metric is therefore conservative.
- **Explaining negatives.** Grad-CAM for the *pneumonia* logit on a negative image shows weak evidence *for* pneumonia, so maps for true negatives should not be read as "why it said no".
- **Single model, single seed.** The results come from one CPU-budget training run.
- **Not a medical device.** This is research code; it is not validated for clinical use.

## Data and licences

- **Code:** MIT.
- **RSNA images:** subject to the competition's data-use terms.
- **Kermany images:** CC BY 4.0 (Mendeley Data, doi:10.17632/rscbjbr9sj.2).
- **This repository:** contains no image data. The figures contain small derived thumbnails for illustration.

## References

- Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.
- Chattopadhay et al. *Grad-CAM++.* WACV 2018.
- Adebayo et al. *Sanity Checks for Saliency Maps.* NeurIPS 2018.
- Zhang et al. *Top-down Neural Attention by Excitation Backprop* (pointing game). IJCV 2018.
- Wang et al. *Score-CAM* (energy-based pointing game). CVPRW 2020.
- Rajpurkar et al. *CheXNet.* arXiv 2017.
- Zech et al. *Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs.* PLOS Medicine 2018.
- DeGrave, Janizek & Lee. *AI for radiographic COVID-19 detection selects shortcuts over signal.* Nature Machine Intelligence 2021.
- Saporta et al. *Benchmarking saliency methods for chest X-ray interpretation.* Nature Machine Intelligence 2022.
- Shih et al. *Augmenting the NIH Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia* (RSNA). Radiology: AI 2019.
- Kermany et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell 2018.
- Cohen et al. *TorchXRayVision.* MIDL 2022.
