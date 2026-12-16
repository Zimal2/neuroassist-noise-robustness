# EEG-YOLO: finding abnormal EEG events as objects

Extension of the NeuroAssist reproduction in this repository. NeuroAssist labels
each 2 s window per channel; EEG-YOLO finds each event as a **box**:

- every 4-second, 21-channel EEG window is drawn as a 640×640 trace image;
- a YOLOv8s detector draws a box around each abnormal event;
- box left/right edges = event start/end time, top/bottom = channels;
- 3 classes: Epileptiform, Slowing, Low Voltage.

## Main results

NMT test data, 5-fold split by recording, mean of 5 folds:

| Model | Event F1 | Window F1 | Event recall |
|---|---|---|---|
| Baseline YOLOv8s | 0.581 | 0.889 | 0.500 |
| + hard negatives | 0.603 | 0.910 | 0.549 |
| + TUEV training data | 0.605 | 0.913 | 0.561 |
| + 2-model ensemble (threshold 0.13) | **0.616** | **0.926** | **0.587** |

Outside test (80 US recordings from TUEV, never trained on), Epileptiform event
F1: **0.20 → 0.59** after adding TUEV training data.

All tables and their source logs: [results/RESULTS_TABLES.md](results/RESULTS_TABLES.md).
Example test windows: [results/examples/](results/examples/) (green dashed = annotation,
solid = model box with confidence; red Epileptiform, blue Slowing, orange Low Voltage).

Data and trained weights are not included (patient data and size).

## Setup

Tested on Ubuntu, Python 3.12, one NVIDIA RTX 4090 (24 GB), CUDA 12.8.

```bash
python3 -m venv eegenv && source eegenv/bin/activate
pip install -r requirements.txt
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export EEG_LABEL_PARSER=loadWindows_prefix_20260924
cd scripts     # run every script from here (they import each other)
```

Data: NMT-4K EEG and NMT-Events (EDF + annotation CSVs), and TUEV v2.0.1
(Temple University EEG Corpus, free access request).

**Paths:** the scripts use absolute paths from the machine they ran on. Edit:
`build_merged_manifest.py` (NMT4K, OLD_EDF, OLD_CSV), `build_tuev.py` (SRC),
`trainYolo.py` (PROJECT_DIR), and `runners/*.sh`, `runners/env.sh` (W, ROOT, EEG_VENV).
`grep -n "/home/" *.py` lists any others.

## How to run (k = fold 0..4)

```bash
# A. Build the NMT dataset (CPU, a few hours)
python build_merged_manifest.py      # recordings, duplicates removed
python build_merged_folds.py         # 5 folds split by recording
python build_merged_dataset.py       # 4 s windows -> 640x640 images + boxes
python prep_merged_fold.py --fold k  # YOLO train/val/test folders

# B. Baseline (GPU, ~3 h per fold)
python trainYolo.py merged4s_cv{k}

# C. Hard negatives
python prep_fold_noneg.py --fold k
python trainYolo.py merged4s_noneg_cv{k}
python mine_hard_negatives.py
python prep_fold_hneg.py --fold k
python trainYolo.py merged4s_hneg_cv{k}

# D. Add TUEV (outside data)
python build_tuev.py
python prep_fold_tuev.py --fold k
python trainYolo.py merged4s_tuev_cv{k}     # best single model

# E. Evaluate
python eval_tuevtrain.py --folds     # NMT metrics
python eval_tuevtrain_ext.py         # TUEV 80 held-out recordings
python postproc_eval.py              # 2-model ensemble + thresholds
python draw_box_review.py            # review sheets
```

`runners/run_tuevtrain.sh` chains prep → train 5 folds → evaluate, with restarts.

**Metrics.** Event F1: a labelled event is found if a model box (conf ≥ 0.15)
overlaps it in time with IoU ≥ 0.30, one-to-one matching. Window F1: does a
4 s window with an event get any box (conf ≥ 0.08)?

## Other scripts

`scripts/` also holds every experiment tried, kept for completeness. Ones with no
gain (see RESULTS_TABLES.md): `prep_fold_confneg.py`, `prep_fold_abs.py`,
`build_tuev_notch.py` / `prep_fold_tuevnotch.py` (60 Hz filter),
`prep_fold_slowsplit.py` (focal/diffuse Slowing). `loadWindows.py`,
`visualization2.py`, `datasetPrep.py` and similar are from the first 10 s / 2 s version.
