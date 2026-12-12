# NeuroAssist reproduction: notes

Paper: Alqarni et al., *NeuroAssist: Open-Source Automatic Event Detection in Scalp EEG*, IEEE Access 12 (2024), doi:10.1109/ACCESS.2024.3492673
Authors' code: `code/`, cloned from github.com/dll-ncai/Localization-of-Abnormalities-in-EEG-Waveforms. Left unmodified.
Port used here: `repro/`. Outputs go to `work/`.

## Data
- NMT-Events copy: `/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_new/NMT_events`. It is read only.
- Split file: `labels_updated.csv`. It lists 1,074 records (960 normal, 114 abnormal) in train/valid/test. The authors' code drops ages under 6, and records with a blank age are dropped too. That leaves 887 records: 536/94/165 normal and 57/17/18 abnormal (train/valid/test).
- Compared with the authors' `code/data_split.csv`:
  - `0000037` is abnormal here and normal there. The dataset holds two different files with that name; we use `abnormal/0000037.edf`, which has 46 annotated events.
  - `0000725` is missing from `labels_updated.csv`.
  - 5 records are in a different split.

## Pipeline (`repro/`)
1. `step1_extract.py`: produces the CWT scalogram PNGs (scales 1 to 23; mexh, morl, gaus1, gaus2) and, for each image, the 115 CWT-statistic features of the same window. It ports the authors' `img_extractor.ipynb`.
2. `step2_ml.py`: trains a Decision Tree, a Random Forest and a linear SVM on StandardScaler → PCA(99%) features. It ports `machinelearning_models.ipynb`.
3. `step3_dl.py`: trains EfficientNetB1, VGG16 and GoogLeNet on the images. It ports `deeplearning.ipynb`.

## Deviations from the authors' code, all forced by the data or by library versions
- 55 normal records are stored at 100 Hz. They are resampled to 200 Hz, because the authors' code assumes 200 Hz.
- The label "sharp and delta slow wave" (37 events) is missing from the authors' dictionary and would crash their code. It is mapped to SW, as in Table 1 of the paper.
- `extractlabels()` crashes on pandas ≥ 3 because the arrays it writes to are read-only. It is rewritten with the same arithmetic.
- Events that run past the end of a record are clipped. The authors' code drops them, and in doing so can misalign the start and end arrays.
- The ML features come from the windows saved in step 1, filtered at 1 to 45 Hz as the paper says. The authors' ML notebook re-filters at 2 to 45 Hz.
- tf.data replaces the deprecated ImageDataGenerator. Resizing (nearest-neighbour) and scaling (1/255) are unchanged.

## Faithfully reproduced quirks of the authors' code (they may affect the paper's numbers)
- **Abnormal windows come from the unfiltered signal. Normal windows come from the 1 to 45 Hz filtered, ICA-cleaned signal.** A classifier could therefore separate the classes partly by preprocessing rather than by EEG morphology.
- In normal records only channels 0 to 17 are sampled (the pool had 18 workers), so CZ is never used. Every normal record and channel draws its window indices from the same seeded RNG state.
- The validation set is drawn at random from the merged train+valid images, at window level. Early stopping therefore watches windows from training subjects. The test set stays subject-separate.
- Class weights are computed but never passed to `fit`.
- GoogLeNet is scored with its first auxiliary head (`predictions[1]`). We report the main head as well.
- The authors' SVM cell prints training-set scores. We report test-set scores and log the training-set score next to them.

## Targets (paper Table 2 and Table 3)
Window counts (test): Normal 41,882 · SW 22,806 · SSW 22,371. Train: 149,025 · 94,965 · 63,085. Valid: 25,540 · 16,758 · 11,132.

| Acc | Mexh | Morlet | Gaus1 | Gaus2 |
|---|---|---|---|---|
| Decision Tree | 0.720 | 0.654 | 0.726 | 0.668 |
| Random Forest | 0.732 | 0.632 | 0.714 | 0.716 |
| SVM | 0.708 | 0.653 | 0.704 | 0.675 |
| EfficientNetB1 | 0.745 | 0.684 | 0.754 | 0.750 |
| GoogLeNet | 0.778 | 0.737 | 0.780 | 0.767 |
| VGG16 | 0.751 | 0.792 | 0.750 | 0.730 |

## Results so far (2026-12-11)
Image counts (Morlet; the paper's train/valid columns are after the 15% re-split, so train+valid is compared): Normal 168,909 vs 174,565 · SW 115,350 vs 111,723 · SSW 77,929 vs 74,217. Test: 41,375 vs 41,882 · 23,759 vs 22,806 · 22,622 vs 22,371.

Classic ML, test accuracy, ours (paper):

| | Mexh | Morlet | Gaus1 | Gaus2 |
|---|---|---|---|---|
| Decision Tree | 0.738 (0.720) | 0.603 (0.654) | 0.774 (0.726) | 0.736 (0.668) |
| Random Forest | 0.787 (0.732) | 0.653 (0.632) | 0.801 (0.714) | 0.798 (0.716) |
| SVM, full training set | 0.732 (0.708) | 0.658 (0.653) | 0.749 (0.704) | 0.762 (0.675) |
| SVM, training-set score | 0.784 | 0.768 | 0.778 | 0.816 |
| PCA components | 13 (12) | 17 (16) | 10 (9) | 13 (n/a) |

The paper's SVM numbers sit closer to our test-set scores than to our training-set scores. Our accuracies run about 2 to 9 points higher. A likely cause is that our features come from the image windows (abnormal windows unfiltered, normal windows filtered and ICA-cleaned), whereas the authors re-filter every window at 2 to 45 Hz for ML.

## Final results (2026-12-11): test accuracy, ours (paper, difference)

| Model | Mexh | Morlet | Gaus1 | Gaus2 |
|---|---|---|---|---|
| Decision Tree | 0.738 (0.720, +0.018) | 0.603 (0.654, -0.051) | 0.774 (0.726, +0.048) | 0.736 (0.668, +0.068) |
| Random Forest | 0.787 (0.732, +0.055) | 0.653 (0.632, +0.021) | 0.801 (0.714, +0.087) | 0.798 (0.716, +0.082) |
| SVM | 0.732 (0.708, +0.024) | 0.658 (0.653, +0.005) | 0.749 (0.704, +0.045) | 0.762 (0.675, +0.087) |
| EfficientNetB1 | 0.722 (0.745, -0.023) | 0.713 (0.684, +0.029) | 0.731 (0.754, -0.023) | 0.715 (0.750, -0.035) |
| GoogLeNet | 0.750 (0.778, -0.028) | 0.812 (0.737, +0.075) | 0.769 (0.780, -0.011) | 0.758 (0.767, -0.009) |
| VGG16 | 0.735 (0.751, -0.016) | 0.831 (0.792, +0.039) | 0.751 (0.750, +0.001) | 0.734 (0.730, +0.004) |

- CNNs: mean difference from the paper is +0.000, mean absolute difference 0.024. VGG16 on Gaus1 and Gaus2 is within 0.004.
- Classic ML: on average 0.041 above the paper, most likely because of our feature-window deviation (see above).
- Reproduced: Morlet is the worst wavelet for classic ML; VGG16 with Morlet is the best model overall (0.831 vs 0.792); GoogLeNet beats VGG16 on Mexh, Gaus1 and Gaus2; CNN performance is stable across wavelets.
- Not reproduced: "CNNs outperform CML". Our Random Forest is the best model on Mexh, Gaus1 and Gaus2.
- Morlet CNNs separate Normal windows almost perfectly (VGG16: 99.8%; Mexh VGG16: 86.6%), which fits the unfiltered-abnormal / filtered-normal preprocessing asymmetry in the authors' pipeline.

## Follow-up reruns (2026-12-12): `repro/step4_rerun.py`, `repro/run_rerun.sh`
Outputs: `work_ml_exact/` (authors' exact 2-45 Hz ML features; abnormal windows filtered only, normal windows filtered + ICA), `work_ml_sym/` (same features, every window filtered + ICA), `work_cnn_sym/` (Morlet images, SW/SSW redrawn from the 1-45 Hz + ICA signal; Normal images hard-linked from `work/`). Same window/channel selection and same image counts as the original run.

Test accuracy: paper / original / authors' exact / even cleaning

| | Mexh | Morlet | Gaus1 | Gaus2 |
|---|---|---|---|---|
| DT | .720/.738/.681/.737 | .654/.603/.581/.575 | .726/.774/.761/.747 | .668/.736/.736/.668 |
| RF | .732/.787/.794/.751 | .632/.653/.651/.619 | .714/.801/.793/.735 | .716/.798/.794/.752 |
| SVM | .708/.732/.736/.698 | .653/.658/.651/.600 | .704/.749/.740/.674 | .675/.762/.758/.687 |

Morlet CNNs, original -> even cleaning (Normal recall): VGG16 .831 -> .678 (.998 -> .897); GoogLeNet aux .812 -> .721 (.997 -> .876), main .799 -> .701; EfficientNetB1 .713 -> .672 (1.000 -> .883).

- The authors' exact 2-45 Hz features give the same classical scores as our 1-45 Hz run (within ~0.01), so our above-paper ML numbers are not caused by the filter choice.
- Uneven cleaning inflates every model; the Morlet CNNs lose 0.04-0.15 when both classes are cleaned the same way. The headline VGG16+Morlet result depends on it.
- Evenly cleaned VGG16: validation 0.89 vs test 0.678 (window-level validation leakage).
- Report: `NeuroAssist_reproduction_report.docx`, built by `node repro/make_report.js` (NODE_PATH=repro/node/node_modules).
