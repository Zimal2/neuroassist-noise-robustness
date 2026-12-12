# NeuroAssist reproduction: results

This repository reproduces **"NeuroAssist: Open-Source Automatic Event Detection in Scalp EEG"**
(Alqarni et al., IEEE Access 12, 2024, [doi:10.1109/ACCESS.2024.3492673](https://doi.org/10.1109/ACCESS.2024.3492673))
on the NMT-Events dataset, and tests one weakness we found in its preprocessing.

## The paper in brief

- **Problem.** Neurologists read hours of scalp EEG by eye to find abnormal events such as spikes and slow waves. It is slow and needs scarce experts.
- **What NeuroAssist does.** It labels every 2-second window on every channel as *Normal*, *Slow Wave (SW)* or *Spike and Sharp Wave (SSW)*, so events are both detected and located.
- **How.** Each window is turned into a continuous-wavelet scalogram (Mexican Hat, Morlet, Gaus1 or Gaus2). CNNs (VGG16, GoogLeNet, EfficientNetB1) are trained on the images, and classical models (Decision Tree, Random Forest, SVM) on wavelet statistics as a baseline.
- **Contribution.** The open NMT-Events dataset (1,075 annotated recordings) and open-source code ([dll-ncai/Localization-of-Abnormalities-in-EEG-Waveforms](https://github.com/dll-ncai/Localization-of-Abnormalities-in-EEG-Waveforms)). Best reported result: **0.792 test accuracy** (VGG16, Morlet).

## What we did

- Ported the authors' notebooks to current libraries (`repro/`) and ran the full pipeline: 3 classical models + 3 CNNs, each on 4 wavelets, so **24 results**.
- Data: our NMT-Events copy with the split in `labels_updated.csv`. The authors' code keeps patients aged 6 or over, which leaves **887 recordings** (795 normal, 92 abnormal).
- Our window counts per class are within **1–5%** of the paper's Table 2.
- Two follow-up reruns: the classical models with the authors' exact feature filtering, and the models with **every window cleaned the same way** (see Key finding).

## Dataset issues resolved

| Issue | What went wrong | State in our copy |
|---|---|---|
| Midnight wrap | Recordings starting before midnight gave negative event times, so their events fell outside every window. | Fixed in the event files. All 9,939 events have positive times. |
| Clipped clocks | Annotation times did not line up with the EDF recording, displacing events. | Fixed in the event files. No event runs past the end of its recording. |
| Sample rate | 55 recordings are stored at 100 Hz, the rest at 200 Hz; the authors' code assumes 200 Hz, so these windows would be 4 s long. | Resampled to 200 Hz in our code (`repro/nmt.py`). |
| Unmapped label | 37 events labelled "sharp and delta slow wave" are missing from the authors' label dictionary and crash their code. | Mapped to Slow Waves, as in the paper's Table 1. |
| Events past the end | The authors' code drops such events and can misalign start and end times. | Clipped to the recording instead. |

Our split also differs from the authors' `data_split.csv` in 17 recordings: 14 normal recordings with a blank age in ours (invalid ages in theirs), `0000725` missing from ours, `0000037` abnormal in ours and normal in theirs, and `0000577` in our test set but their training set.

## Output images

The pipeline turns every selected 2-second window on one channel into a **scalogram**: a 192×192 PNG of its continuous wavelet transform (x = time, y = wavelet scale 1–23, fast at the top and slow at the bottom; colour = coefficient value, nipy_spectral colour map). The CNNs are trained on these images.

- **1,786,258 images** in total (about 20 GB): roughly 450,000 per wavelet, split into train, valid and test folders by class (Normal, Slow Waves, Spike and Sharp Waves).
- **449,944 more** Morlet images for the even-cleaning rerun, with the abnormal windows redrawn from the cleaned signal.
- The images are too large for GitHub, so they are not in this repository; `repro/step1_extract.py` regenerates them.

![Example scalograms per wavelet and class](results/figures/scalogram_examples.png)

Slow waves show up as large, low-frequency blobs at the bottom; spikes as sharp, narrow ridges. The rerun redraws abnormal windows from the cleaned signal, which changes how they look:

![Same spike window, raw vs cleaned](results/figures/ssw_raw_vs_cleaned.png)

## Results

![Test accuracy: our reproduction vs the paper](results/figures/accuracy_vs_paper.png)

Test accuracy, ours (paper). **Bold**: our best model for each wavelet.

| Model | Mexican Hat | Morlet | Gaus1 | Gaus2 |
|---|---|---|---|---|
| Decision Tree | 0.738 (0.720) | 0.603 (0.654) | 0.774 (0.726) | 0.736 (0.668) |
| Random Forest | **0.787** (0.732) | 0.653 (0.632) | **0.801** (0.714) | **0.798** (0.716) |
| SVM | 0.732 (0.708) | 0.658 (0.653) | 0.749 (0.704) | 0.762 (0.675) |
| EfficientNetB1 | 0.722 (0.745) | 0.713 (0.684) | 0.731 (0.754) | 0.715 (0.750) |
| GoogLeNet | 0.750 (0.778) | 0.812 (0.737) | 0.769 (0.780) | 0.758 (0.767) |
| VGG16 | 0.735 (0.751) | **0.831** (0.792) | 0.751 (0.750) | 0.734 (0.730) |

- **The CNNs reproduce:** on average within 0.024 of the paper (mean difference 0.000).
- **The classical models score higher:** +0.041 on average. Random Forest with Mexican Hat, the proposal's target, gets 0.787 accuracy and 0.766 macro F1 (paper: 0.732 and 0.667).
- **Reproduced:** VGG16 with Morlet is the best model; Morlet is the weakest wavelet for the classical models; GoogLeNet beats VGG16 on Mexican Hat, Gaus1 and Gaus2.
- **Not reproduced:** "CNNs outperform classical machine learning". Random Forest is our best model on three of the four wavelets.

GoogLeNet is scored with its first auxiliary head, as in the authors' code. All numbers come from the JSON files in `results/`.

## Key finding: uneven cleaning inflates the scores

The authors' code processes the two classes differently: **normal windows are band-pass filtered and ICA-cleaned, abnormal windows come from the raw signal.** A model can then separate the classes by "clean vs raw" rather than by the EEG event. We reran the models with every window filtered and ICA-cleaned the same way.

![Effect of cleaning all windows the same way](results/figures/even_cleaning_effect.png)

| Model | Authors' preprocessing | Even cleaning | Change |
|---|---|---|---|
| VGG16, Morlet | 0.831 | 0.678 | −0.153 |
| GoogLeNet, Morlet | 0.812 | 0.721 | −0.091 |
| EfficientNetB1, Morlet | 0.713 | 0.672 | −0.041 |
| Random Forest (4 wavelets, mean) | 0.760 | 0.714 | −0.046 |
| SVM (4 wavelets, mean) | 0.725 | 0.665 | −0.061 |

- The Morlet CNNs recognised **99.8%** of normal windows with uneven cleaning; with even cleaning that falls to **88–90%**.
- The paper's headline model drops from 0.831 to **0.678**. Under even cleaning, Random Forest (0.735–0.752 on Mexican Hat, Gaus1 and Gaus2) scores higher than every Morlet CNN.
- Recomputing the classical features exactly as the authors do (2–45 Hz instead of 1–45 Hz) changes their scores by less than 0.01, so our higher classical numbers are not caused by our filter choice.
- Limits: only Morlet was retrained with even cleaning for the CNNs, and each result is a single run.

## EEG with detected events

What the model does on real recordings: each figure shows 20 s of a test recording (19 channels), with the neurologists' annotations as **shaded areas** and the model's predictions as **coloured bars under each trace**. Model: GoogLeNet, Morlet, from the even-cleaning rerun (test accuracy 0.721). Built by `repro/make_eeg_overlays.py`.

**0000851, slow waves (82% of windows agree):** the model finds the frontal slow-wave bursts at 43–47 s and 56–62 s, but labels part of them as spikes, and adds a few false alarms on T5, T6 and O2.

![EEG 0000851 with annotated and predicted events](results/figures/eeg_overlay_0000851.png)

**0000893, spikes and sharp waves (50% agree):** dense spike activity on almost every channel; the model marks most of it as abnormal, but misses some channels and calls some windows slow waves.

![EEG 0000893 with annotated and predicted events](results/figures/eeg_overlay_0000893.png)

**0000993, continuous slowing (21% agree):** the model flags nearly every window as abnormal, which is right, but mostly as spikes rather than slow waves, the confusion seen in the test scores (SW recall 0.61 for this model).

![EEG 0000993 with annotated and predicted events](results/figures/eeg_overlay_0000993.png)

## Why our numbers differ from the paper

Likely reasons, none tested separately:

1. **Corrected event timings** (above): cleaner labels raise accuracy, and fit our 3–5% more SW and SSW windows.
2. **Split differences:** with only about 17 abnormal test patients, moving one recording changes accuracy noticeably.
3. **The 100 Hz recordings:** resampled here, read as 200 Hz by the authors' code.
4. **Single runs and library versions:** CNN results vary by about ±0.02–0.03 between runs; ICA component selection can differ between MNE versions.

The even-cleaning comparison is not affected by these, because both runs use the same data.

## How to run

```bash
python -m venv .venv && .venv/bin/pip install mne pywavelets scikit-learn pandas python-picard matplotlib "tensorflow[and-cuda]"
# set DATA in repro/nmt.py to your NMT-Events folder
.venv/bin/python -I repro/step1_extract.py --jobs 8     # scalogram images and features (about 25 GB)
.venv/bin/python -I repro/step2_ml.py                   # Decision Tree, Random Forest, SVM
.venv/bin/python -I repro/step3_dl.py                   # VGG16, GoogLeNet, EfficientNetB1 (GPU)
.venv/bin/python -I repro/step4_rerun.py --jobs 6       # follow-up feature sets and even-cleaning images
.venv/bin/python -I repro/make_figures.py               # result figures in results/figures/
.venv/bin/python -I repro/make_examples.py              # example scalogram figures
.venv/bin/python -I repro/make_eeg_overlays.py 0000851.edf 0000893.edf 0000993.edf   # EEG with detected events (GPU)
```

Extraction and SVM training take hours; the CNNs take about a day on one RTX 4090. More detail: [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md) and the [Word report](NeuroAssist_reproduction_report.docx).
