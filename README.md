# NeuroAssist Reproduction and EEG-YOLO: from Window Labels to Event Boxes

> The repository name (`neuroassist-noise-robustness`) comes from the original proposal. The planned noise-robustness study was replaced by the EEG-YOLO extension; see [PROPOSAL.md, Section 6](PROPOSAL.md#6-update-december-2026-change-of-extension).

Python Capstone (Track A): reproduce and extend
**"NeuroAssist: Open-Source Automatic Event Detection in Scalp EEG"** (IEEE Access, 2024, [doi:10.1109/ACCESS.2024.3492673](https://doi.org/10.1109/ACCESS.2024.3492673)).

- **Reproduce:** Table 3, Random Forest + Mexican Hat wavelet (accuracy 0.732, macro F1 0.667)
- **Extend:** EEG-YOLO, detecting each EEG event as a box in time × channels with YOLOv8s, tested on outside data (TUEV). Code and results: **[eeg-yolo/](eeg-yolo/)**
- **Paper:** [paper/](paper/) (IEEE LaTeX source `main.tex` with figures)
- **Proposal:** [PROPOSAL.md](PROPOSAL.md) (original plan, plus a December update on the change of extension)

## Status

| Part | Status |
|---|---|
| Reproduce the paper (all 24 models) | Done |
| Follow-up: fair preprocessing test | Done |
| Extension: EEG-YOLO event boxes ([eeg-yolo/](eeg-yolo/)), replaces the proposal's noise study | Done: event F1 0.616, window F1 0.926 (NMT, 5-fold); TUEV event F1 0.20 → 0.59 |

## Results at a glance

Full write-up with figures: **[RESULTS.md](RESULTS.md)** (the paper in brief, dataset issues resolved, all scores, key finding, EEG examples).

Slides (9, reproduction + EEG-YOLO next step): **[PDF](presentation/NeuroAssist_EEG-YOLO_Zimal_Fatima.pdf)** · [PowerPoint](presentation/NeuroAssist_EEG-YOLO_Zimal_Fatima.pptx)

- Reproduced all 24 models (3 classical + 3 CNNs × 4 wavelets) on 887 NMT-Events recordings; window counts within 1–5% of the paper.
- **Proposal target, Random Forest + Mexican Hat: 0.787 accuracy, 0.766 macro F1** (paper: 0.732, 0.667).
- CNNs match the paper within 0.024 on average; the best model is VGG16 + Morlet (0.831; paper 0.792).
- Not reproduced: "CNNs beat classical ML". Random Forest is our best model on three of the four wavelets.

Test accuracy, ours (paper). **Bold**: our best model for each wavelet.

| Model | Mexican Hat | Morlet | Gaus1 | Gaus2 |
|---|---|---|---|---|
| Decision Tree | 0.738 (0.720) | 0.603 (0.654) | 0.774 (0.726) | 0.736 (0.668) |
| Random Forest | **0.787** (0.732) | 0.653 (0.632) | **0.801** (0.714) | **0.798** (0.716) |
| SVM | 0.732 (0.708) | 0.658 (0.653) | 0.749 (0.704) | 0.762 (0.675) |
| EfficientNetB1 | 0.722 (0.745) | 0.713 (0.684) | 0.731 (0.754) | 0.715 (0.750) |
| GoogLeNet | 0.750 (0.778) | 0.812 (0.737) | 0.769 (0.780) | 0.758 (0.767) |
| VGG16 | 0.735 (0.751) | **0.831** (0.792) | 0.751 (0.750) | 0.734 (0.730) |

![Test accuracy: our reproduction vs the paper](results/figures/accuracy_vs_paper.png)

### Key finding: uneven cleaning inflates the scores

The authors' code filters and ICA-cleans the **normal** windows but leaves the **abnormal** windows raw, so a model can learn "clean vs raw" instead of the EEG event. With every window cleaned the same way:

| Model | Authors' preprocessing | Even cleaning |
|---|---|---|
| VGG16, Morlet | 0.831 | **0.678** |
| GoogLeNet, Morlet | 0.812 | **0.721** |
| EfficientNetB1, Morlet | 0.713 | **0.672** |
| Random Forest (mean of 4 wavelets) | 0.760 | **0.714** |
| SVM (mean of 4 wavelets) | 0.725 | **0.665** |

Under fair preprocessing, Random Forest (0.735–0.752 on Mexican Hat, Gaus1 and Gaus2) scores higher than every Morlet CNN.

![Effect of cleaning all windows the same way](results/figures/even_cleaning_effect.png)

### What the model sees and finds

Each 2 s window on each channel becomes a wavelet scalogram image; the CNNs classify these. Below, 20 s of a test recording: neurologists' annotations shaded, model predictions as bars under each trace.

![EEG 0000851 with annotated and predicted events](results/figures/eeg_overlay_0000851.png)

### Dataset issues resolved

Midnight-crossing recordings (negative event times) and clock mismatches between recordings and event files were fixed in the event files; all 9,939 events now fall inside their recordings. 55 recordings stored at 100 Hz are resampled to 200 Hz, and 37 "sharp and delta slow wave" events (missing from the authors' label dictionary) are mapped to Slow Waves. Details in [RESULTS.md](RESULTS.md#dataset-issues-resolved).

## Repository layout

| Path | Contents |
|---|---|
| `PROPOSAL.md` | One-page project proposal |
| `docs/` | Benchmark paper PDF and venue-rank evidence |
| `repro/` | Reproduction pipeline: a port of the authors' code (`step1_extract.py` images and features, `step2_ml.py` classical models, `step3_dl.py` CNNs, `step4_rerun.py` follow-up reruns) |
| `results/` | Test results (JSON) for all 24 models, plus the follow-up reruns (`rerun_ml_exact/`, `rerun_ml_sym/`, `rerun_cnn_sym/`) |
| `RESULTS.md` | Results write-up: paper summary, dataset fixes, scores, figures |
| `presentation/` | Slide deck as PDF and PowerPoint |
| `results/figures/` | Figures used in RESULTS.md and this README (built by `repro/make_figures.py`, `make_examples.py`, `make_eeg_overlays.py`) |
| `REPRODUCTION_NOTES.md` | Reproduction notes: deviations, dataset differences, results |
| `NeuroAssist_reproduction_report.docx` | Reproduction report (built by `repro/make_report.js`) |
| `eeg-yolo/` | Extension: EEG-YOLO code (`scripts/`, `runners/`), results tables and example images; see its README |

## Data

The NMT-Events dataset is **not** included in this repository (about 10 GB). Download it from
<https://dll.seecs.nust.edu.pk/downloads/>, then set `DATA` in `repro/nmt.py` to its folder. Steps to run the pipeline are in [RESULTS.md](RESULTS.md#how-to-run).

## Original code

Authors' reference implementation: <https://github.com/dll-ncai/Localization-of-Abnormalities-in-EEG-Waveforms>

## Python skills profile

Kaggle target: 2 public notebooks with clear write-ups (sources also in [kaggle/](kaggle/)).

1. [EEG Wavelet Scalograms (NeuroAssist method)](https://www.kaggle.com/code/zimalf446/eeg-wavelet-scalograms-neuroassist-method): CWT with 4 wavelets plus a Random Forest on PhysioNet EEG, eyes open vs closed.
2. [EEG-YOLO: Eye-Blink Detection with YOLOv8](https://www.kaggle.com/code/zimalf446/eeg-yolo-eye-blink-detection-with-yolov8): EEG drawn as images, YOLOv8n boxes for eye blinks, scored with event F1.
