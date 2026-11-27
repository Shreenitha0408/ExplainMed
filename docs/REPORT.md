# Right for the Right Reasons? An Explainability Audit of a Chest X-ray Pneumonia Classifier

**Shreenitha** · B.Tech (Hons) Artificial Intelligence and Data Science, R.M.K. College of Engineering and Technology

---

## Abstract

Deep-learning classifiers for chest radiographs are usually evaluated by discrimination alone. That leaves open whether they detect pathology or exploit spurious correlations in the training data. We train a DenseNet-121 pneumonia classifier on the RSNA Pneumonia Detection Challenge data (26,684 radiographs). It reaches a test AUROC of 0.881 (95% CI 0.869–0.893). We then audit its Grad-CAM explanations on four axes:

- **Agreement with 9,555 radiologist bounding boxes.** For correctly detected pneumonia, the Grad-CAM peak falls inside a radiologist box in 82.4% of cases. It beats a dataset-prior baseline on the pointing game (72.4% vs 60.8%), but not on pixel-level IoU (0.268 vs 0.296).
- **Placement relative to automatically segmented lung fields.**
- **Causal occlusion and acquisition-confound probes.** With the lungs blanked out, the model still scores AUROC 0.685. Its score also separates portable AP from PA films with AUROC 0.837, which shows it has encoded acquisition view, a known proxy for disease severity in this dataset.
- **A model-randomisation sanity check.** Grad-CAM passes it.

On an external paediatric dataset, ranking ability partly transfers (AUROC 0.838). However, sensitivity at the original operating point falls to 0.223, and attention frequently moves onto burned-in laterality markers: only 52% of external true positives have their peak inside the lungs, vs 96.5% internally. We release the full pipeline, including a blinded rating tool for a clinician-led plausibility review.

---

## 1. Introduction

A model that is right for the wrong reasons fails silently when the wrong reasons change. In chest radiography, several such reasons are documented:

- hospital-specific tokens and markers (Zech et al., 2018);
- dataset-source artefacts in COVID-19 detectors (DeGrave et al., 2021);
- image acquisition properties such as AP vs PA projection, which correlate with how sick a patient is.

Saliency maps such as Grad-CAM (Selvaraju et al., 2017) are the most common tool for inspecting these models. But a heatmap shown without a reference is anecdote, not evidence, and saliency methods can themselves be unfaithful (Adebayo et al., 2018).

This project treats explanation as something to be **measured**. Its contributions are:

1. **Quantitative localisation** against radiologist boxes, compared with explicit *non-learned* baselines (dataset prior, centre bias, uniform map), and stratified by prediction outcome.
2. **Anatomical plausibility** without manual annotation, using an independent pretrained lung segmenter.
3. **Causal probes** that test the decision rather than the explanation: lung occlusion, and the AP/PA acquisition confound.
4. **Faithfulness check** of the explanation method itself (cascading weight randomisation).
5. **External validation** of both performance *and* explanation behaviour under domain shift.
6. **A blinded manual-review protocol** with tooling, for clinician raters.

## 2. Data

**RSNA Pneumonia Detection Challenge** (Shih et al., 2019), stage-2 training set:

- 26,684 frontal chest radiographs from the NIH ChestX-ray14 collection, one image per patient.
- **Labels:** *Lung Opacity* (positive, n = 6,012), *Normal* (8,851), and *No Lung Opacity / Not Normal* (11,821). The latter two are treated as negative.
- **Boxes:** positive images carry 9,555 radiologist bounding boxes.
- **Preprocessing:** DICOMs were min-max scaled and resized to 256 px.
- **Split:** stratified 70/15/15 into train (18,678), validation (4,003) and test (4,003, 902 positive). With one image per patient, this is a patient-level split.
- **Metadata used for subgroup analysis:** ViewPosition (AP/PA), sex and age, from the DICOM headers.

**External test set:** Kermany et al. (2018) paediatric test split. It has 624 images (390 pneumonia, 234 normal) of children aged 1–5 from Guangzhou Women and Children's Medical Center. The population, hospital, country and age group all differ from RSNA.

## 3. Methods

### 3.1 Classifier
- **Model:** ImageNet-pretrained DenseNet-121 (the CheXNet backbone) with a single logit.
- **Input:** 224 px, ImageNet normalisation.
- **Augmentation:** small affine transformations (±7°, ±4% shift, ±7% scale) and brightness/contrast jitter. **No horizontal flips**, because a mirrored chest radiograph is anatomically implausible.
- **Loss:** binary cross-entropy with positive-class weight 3.44 (the inverse class ratio).
- **Optimiser:** AdamW (lr 3e-4, weight decay 1e-4), quarter-epoch warm-up then cosine decay, batch size 32, 5 epochs.
- **Compute budget:** CPU only. The stem and first two dense blocks were frozen.
- **Model selection:** by validation AUROC. The decision threshold maximises Youden's J on validation and is then fixed.

### 3.2 Explanations
- **Methods:** Grad-CAM and Grad-CAM++ on the final DenseNet feature map (`norm5`, 7×7), for the pneumonia logit, upsampled to 224 px and min-max normalised.

### 3.3 Localisation metrics (positive test images, n = 902)
- **Pointing game:** whether the saliency peak lies inside the union of the radiologist boxes.
- **Energy in box:** the fraction of saliency mass inside the boxes. A uniform map scores the box-area fraction (0.129 on average).
- **IoU** between the boxes and the map thresholded at 0.5 × its maximum.

Every metric is compared with three baselines that never look at the image:

- **Dataset prior:** the mean training-box mask. It encodes "pneumonia is usually in the lower and mid zones".
- **Centre Gaussian:** a centre-biased map.
- **Uniform:** a flat map.

A saliency method earns credit only for what it adds beyond these.

### 3.4 Anatomical plausibility
- **Lung segmentation:** both lungs were segmented with torchxrayvision's pretrained PSPNet (ChestX-Det), on 1,500 test images: all positives plus 598 random negatives (a CPU budget limit).
- **Metrics:** saliency energy inside the lungs, and whether the peak is inside the lungs.
- **Automatic category per image** (mirroring the manual rubric): **A**, peak inside a box; **B**, peak inside the lungs but outside any box; **C**, peak outside the lungs.

### 3.5 Shortcut probes
- **Lung occlusion:** re-score the images with (i) lung pixels replaced by the image mean, and (ii) all *non*-lung pixels replaced. A model that relies only on the lungs should fall to chance in (i).
- **View-position confound:** measure (a) AUROC of the label predicted from view alone, (b) AUROC of the model score for predicting AP vs PA, overall and among negatives only, and (c) model AUROC within each view.

### 3.6 Sanity check
Weights were re-initialised cumulatively from the classifier head down to the stem (7 stages), on 100 positive test images. For each stage we report the Spearman rank correlation and the top-10% pixel overlap between the randomised-model map and the trained-model map.

### 3.7 Statistics
95% confidence intervals use 1,000 percentile-bootstrap resamples (500 for the occlusion runs).

## 4. Results

### 4.1 Classification (RSNA test, n = 4,003)

| Metric | Value [95% CI] |
|---|---|
| AUROC | **0.881** [0.869, 0.893] |
| AUPRC (prevalence 0.225) | 0.693 [0.660, 0.725] |
| Sensitivity | 0.813 [0.788, 0.838] |
| Specificity | 0.778 [0.763, 0.793] |
| Precision | 0.516 [0.489, 0.542] |
| F1 | 0.631 [0.608, 0.654] |
| Balanced accuracy | 0.795 [0.781, 0.811] |
| Brier score | 0.132 [0.125, 0.139] |
| ECE (15 bins) | 0.119 [0.108, 0.130] |

The confusion matrix is TP 733, FN 169, FP 688, TN 2,413. Validation AUROC peaked at epoch 1 (0.879) and declined slowly afterwards (0.871 at epoch 5) while training loss kept falling, a sign of mild over-fitting.

Calibration is imperfect (ECE 0.119; Figure 2). This is the expected effect of class-weighted training, which shifts probabilities upwards. Temperature scaling on the validation split would be the standard fix.

**Errors are clinically structured.** 676 of the 688 false positives (98%) are *No Lung Opacity / Not Normal* films, i.e. abnormal radiographs without pneumonia-like opacity. The model flags 38.0% of those, but only 0.9% of *Normal* films.

**Subgroups** (threshold fixed):

| Subgroup | n | Prevalence | AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| AP view | 1,833 | 0.387 | 0.826 | 0.886 | **0.546** |
| PA view | 2,170 | 0.088 | 0.857 | **0.542** | 0.910 |
| Female | 1,681 | 0.217 | 0.886 | 0.819 | 0.793 |
| Male | 2,322 | 0.231 | 0.877 | 0.808 | 0.768 |
| Age < 40 | 1,384 | 0.250 | 0.901 | 0.850 | 0.790 |
| Age 40–59 | 1,754 | 0.216 | 0.875 | 0.799 | 0.774 |
| Age ≥ 60 | 865 | 0.205 | 0.851 | 0.768 | 0.769 |

Performance is similar across sexes and declines moderately with age. The view split is the striking result: the same threshold produces very different error profiles on AP and PA films (Section 4.4).

### 4.2 Localisation against radiologist boxes (n = 902 positives)

| Method | Pointing game | Energy in box | IoU @ 0.5 |
|---|---|---|---|
| **Grad-CAM** | **0.724** [0.694, 0.753] | **0.367** [0.354, 0.380] | 0.268 [0.256, 0.280] |
| Grad-CAM++ | **0.744** [0.713, 0.772] | 0.343 [0.331, 0.355] | 0.271 [0.260, 0.281] |
| Dataset prior map | 0.608 [0.576, 0.642] | 0.317 [0.303, 0.331] | **0.296** [0.285, 0.307] |
| Centre Gaussian | 0.129 [0.106, 0.150] | 0.213 [0.203, 0.222] | 0.252 [0.242, 0.262] |
| Uniform (chance) | n/a | 0.129 | n/a |

By outcome, Grad-CAM localisation is strong for **true positives** (pointing game 0.824, energy in box 0.421) and poor for **false negatives** (0.290 and 0.134). In other words, when the model misses pneumonia it is also not looking at the opacity. Explanation quality and prediction correctness are linked.

**Interpretation.** Both Grad-CAM variants beat every image-agnostic baseline on the pointing game and on energy in the box, so they contain image-specific localisation information. Neither beats the dataset prior on IoU: at 7×7 resolution, Grad-CAM can show *where* the evidence is but cannot outline the lesion. This matches the large saliency benchmark of Saporta et al. (2022). Claims that Grad-CAM "segments" pathology should therefore be treated with caution.

### 4.3 Anatomical plausibility (n = 1,500)

| Outcome | n | Grad-CAM energy in lungs | Grad-CAM peak in lungs | Grad-CAM++ peak in lungs |
|---|---|---|---|---|
| True positive | 733 | 0.610 | **0.965** | 0.973 |
| False negative | 169 | 0.280 | 0.450 | 0.787 |
| False positive | 135 | 0.550 | 0.874 | 0.904 |
| True negative | 461 | 0.119 | 0.158 | 0.857 |
| Uniform map (chance) | | 0.287 | | |

For positive predictions, attention sits in the lungs about 87–97% of the time. Only 20 of 733 true positives (2.7%) have a Grad-CAM peak outside the segmented lungs.

A preliminary, informal visual inspection of these 20 cases (non-clinical, and not the blinded review of Section 5) found:

- **9 of 20** peak on laterality markers ("L", "PORTABLE"), image borders, the lateral chest wall or arm, or the neck. These are shortcut candidates.
- **8 of 20** are dense consolidations or white-out lungs that the segmenter failed to include. Here the attention is plausible and the anatomy metric is wrong.
- **3 of 20** are diffuse or ambiguous.

The anatomical metric is therefore conservative: it over-counts "outside the lungs" on the most severe cases.

For **true negatives**, Grad-CAM for the *pneumonia* logit is almost empty inside the lungs (peak inside the lungs in 15.8% of cases), while Grad-CAM++ places it there 85.7% of the time. The two methods disagree sharply on images with no positive evidence. Maps for negative predictions should not be read as explanations of "why not pneumonia".

### 4.4 Shortcut probes

**Lung occlusion** (n = 1,500):

| Input | AUROC [95% CI] |
|---|---|
| Original | 0.879 [0.861, 0.895] |
| Only lungs visible | 0.872 [0.854, 0.889] |
| Lungs occluded | **0.685** [0.659, 0.712] |

The lungs carry almost all of the model's discriminative signal: removing everything else costs only 0.007 AUROC. Yet with the lungs blanked out, the model still ranks pneumonia cases well above chance. Part of this residual signal may be genuine, such as pleural or mediastinal changes, and part may come from segmentation leakage on consolidated lungs (Section 4.3). However, it is consistent with the acquisition confound below.

**View-position confound** (full test split):

| Quantity | Value |
|---|---|
| Pneumonia prevalence, AP vs PA | 0.387 vs 0.088 |
| Share of AP films, positives vs negatives | 0.787 vs 0.362 |
| AUROC of the label from **view alone** (no image) | 0.712 |
| AUROC of the **model score for predicting AP vs PA** | **0.837** |
| … among negatives only | **0.795** |
| Model AUROC overall / within AP / within PA | 0.881 / 0.826 / 0.857 |

Portable AP films are taken of patients too ill to stand. They show a magnified heart, different scapular position and more support devices, and in this dataset they are four times as likely to be positive. The model's output separates AP from PA films even among patients *without* pneumonia. This is direct evidence that its score partly encodes acquisition view. Discrimination within each view is lower than overall, so part of the headline AUROC is explained by the model separating views.

The clinical consequence shows at the fixed threshold. On AP films the model flags almost half of the negatives (specificity 0.546). On PA films it misses almost half of the positives (sensitivity 0.542).

### 4.5 Sanity check (n = 100)

| Randomised down to | head | norm5 | block 4 | block 3 | block 2 | block 1 | stem |
|---|---|---|---|---|---|---|---|
| Spearman ρ | 0.34 | −0.14 | 0.29 | 0.00\* | −0.21 | 0.00\* | −0.23 |
| Top-10% overlap | 0.53 | 0.07 | 0.34 | 0.04 | 0.04 | 0.04 | 0.05 |

\*All maps at these stages were all-zero (no positive gradient), so they carry no ranking information and are scored as 0.

Randomising only the 1,025-parameter classifier head already reduces the rank correlation to 0.34. Deeper randomisation drives it to zero or negative. Grad-CAM therefore depends on the learned weights and passes the Adebayo et al. test. The partial recovery at block 4 reflects the map partly following image structure once the head and `norm5` are random. This is a known property of gradient-weighted activation maps and a reason not to over-interpret fine detail.

### 4.6 External validation (Kermany paediatric, n = 624, prevalence 0.625)

| Metric | Value [95% CI] |
|---|---|
| AUROC | 0.838 [0.806, 0.870] |
| Sensitivity at the RSNA threshold | **0.223** [0.185, 0.262] |
| Specificity at the RSNA threshold | 0.970 [0.946, 0.991] |
| ECE | 0.359 [0.328, 0.392] |
| Grad-CAM peak inside lungs (all / true positives) | 0.171 / **0.517** |
| Grad-CAM energy inside lungs (all images) | 0.193 (chance 0.371) |

Ranking ability partly survives a shift in hospital, country and age group, but the deployed operating point does not: the model misses 78% of paediatric pneumonia at the RSNA threshold. Recalibrating on external labels would move the threshold from 0.44 to 0.21, which is not possible in a real deployment without local data.

Explanations degrade in parallel. Even for correctly detected cases, attention leaves the lungs about half the time, and many maps peak on the burned-in **"R" laterality marker** that is characteristic of this dataset (Figure 8). This reproduces, in a small study, the failure mode reported by Zech et al. (2018): models that perform well internally can rely on site-specific tokens that do not transfer.

## 5. Manual review protocol (tooling released; ratings pending)

`explainmed.rater` builds a self-contained HTML sheet. It contains 200 cases sampled 50 per outcome (TP/FP/FN/TN), shuffled and blinded to label, probability and box. Raters assign one rubric category per case:

- **A.** Plausible: on lung parenchyma with a visible abnormality.
- **B.** Partly plausible: in the lungs but off-target.
- **C.** Implausible: outside the lungs (marker, border, device, shoulder, abdomen).
- **D.** Uninformative: diffuse.

Raters also tick the non-lung structures attracting attention. The analysis script reports Cohen's κ between two raters, consensus rates per outcome, and agreement between the raters and the automatic categories of Section 3.4.

The planned study is two raters, ideally including one with clinical training. The rate of clinically implausible maps will be reported only on consensus cases.

## 6. Limitations

- **Annotation proxy:** RSNA boxes mark opacities; they are not full clinical ground truth.
- **Segmenter failure:** the lung segmenter fails on dense consolidation, biasing anatomy metrics against the most severe positives.
- **Single run:** one model, one seed, a CPU budget, partial fine-tuning and 5 epochs. The audit conclusions are about *this* model; a GPU run with full fine-tuning and several seeds would make the performance numbers firmer.
- **Unconfirmed occlusion signal:** the occlusion test replaces pixels with the image mean, which is itself out of distribution. Its residual signal is suggestive, not conclusive, and should be confirmed with inpainting-based occlusion.
- **Confounded external set:** the external set differs in several factors at once (age, hospital, equipment, label definition: bacterial and viral pneumonia vs opacity). The causes of the degradation cannot be separated.

## 7. Conclusion and future work

A classifier with a respectable AUROC of 0.88 passes several explanation checks: correct attention for most true positives, better than prior baselines, and a passed sanity check. At the same time it shows three warning signs that a single metric would hide:

- information use outside the lungs;
- strong encoding of acquisition view, with view-dependent error rates;
- a collapse of both operating point and anatomical attention under domain shift.

Next steps:

1. Complete the blinded two-rater review.
2. Train with view-balanced sampling or adversarial view removal, then re-run the audit to test whether the confound shrinks without losing AUROC.
3. Compare Grad-CAM with Integrated Gradients and Score-CAM.
4. Add temperature scaling and per-site recalibration.
5. Extend the same audit to a multi-label model (CheXpert/MIMIC-CXR).

## Figures

All figures are in `reports/densenet121/figures/`:

1. ROC, internal vs external
2. Calibration
3. Localisation vs baselines
4. Saliency inside lungs by outcome
5. Lung occlusion and view confound
6. Sanity check
7. Internal gallery
8. External gallery

## References

See the [README](../README.md#references).
