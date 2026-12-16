# EEG → YOLO: results in tables (updated 2026-12-12, incl. ensemble)

**Task.** 4-second EEG windows are drawn as 640×640 images, and a YOLOv8s model draws boxes on 3 groups: **Epileptiform**, **Slowing** and **Low Voltage**.

**Data.** Corrected NMT-4K + NMT-Events (5,456 recordings), scored with 5-fold cross-validation by recording. The external data is TUEV (TUH EEG Events v2.0.1).

**Metrics.**
- **Event F1:** confidence ≥ 0.15, and a box counts as found when its time overlap (tIoU) with the true event is ≥ 0.30.
- **Window F1:** confidence ≥ 0.08.
- **False alarms (FA/h):** boxes per hour on NMT-4K normal recordings.
- **Priority:** recall first. A missed event is worse than a false box, because a neurologist checks every box.

## 1. Models compared

| Model | Training data | Status |
|---|---|---|
| baseline | NMT event windows + random normal windows | reference |
| hneg | NMT event windows + ~4k **hard negatives** (normal windows where an earlier model wrongly fired) | best on NMT neurologist check |
| confneg | hneg minus uncertain "normal" windows inside abnormal recordings | no gain, dropped |
| abshneg | hneg drawn at absolute amplitude | more false alarms, dropped |
| **hneg + TUEV** | hneg + TUEV train half (2,129 windows ×3) | **best overall / external** |
| hneg + TUEV (60 Hz filter) | as above, TUEV images notch-filtered at 60/120 Hz | no gain, dropped |

## 2. NMT test, 5-fold (mean over folds)

| Metric | baseline | hneg | confneg | abshneg | **hneg + TUEV** | hneg + TUEV (filter) |
|---|---|---|---|---|---|---|
| **Event recall @0.15** | 0.500 | 0.549 | 0.548 | **0.570** | 0.561 | 0.540 |
| Missed events | 85,624 | 77,585 | 77,625 | **74,069** | 75,568 | 78,960 |
| Event recall @0.05 | 0.721 | 0.759 | 0.760 | **0.789** | 0.779 | 0.753 |
| Recall at hneg's false-alarm rate | 0.621 | 0.549 | **0.552** | 0.493 | 0.525 | 0.537 |
| **Event F1** | 0.581 | 0.603 | 0.602 | 0.602 | **0.605** | 0.599 |
| Event precision | **0.698** | 0.673 | 0.669 | 0.640 | 0.660 | 0.677 |
| **Window F1** | 0.889 | 0.910 | 0.908 | **0.919** | 0.913 | 0.907 |
| Window sensitivity | 0.849 | 0.901 | 0.898 | **0.922** | 0.913 | 0.897 |
| Window specificity | **0.717** | 0.624 | 0.629 | 0.604 | 0.593 | 0.620 |
| mAP50 | 0.339 | 0.346 | 0.343 | **0.352** | 0.340 | 0.343 |
| False alarms per hour | **38** | 72 | 69 | 107 | 88 | 75 |
| Recording AUROC | **0.866** | 0.861 | 0.863 | 0.831 | 0.856 | 0.858 |

## 3. NMT test, by group

| Group | Metric | baseline | hneg | confneg | abshneg | **hneg + TUEV** | hneg + TUEV (filter) |
|---|---|---|---|---|---|---|---|
| Epileptiform | Event F1 | 0.505 | 0.530 | 0.527 | 0.516 | **0.530** | 0.526 |
| | Event recall | 0.430 | 0.481 | 0.477 | 0.485 | **0.491** | 0.469 |
| | Window F1 | 0.799 | **0.815** | 0.813 | 0.812 | 0.813 | 0.814 |
| Slowing | Event F1 | 0.481 | 0.503 | 0.506 | **0.513** | 0.503 | 0.504 |
| | Event recall | 0.420 | 0.463 | 0.470 | **0.490** | 0.471 | 0.464 |
| | Window F1 | 0.718 | 0.732 | 0.736 | **0.742** | 0.732 | 0.736 |
| Low Voltage | Event F1 | 0.633 | 0.652 | 0.643 | **0.673** | 0.648 | 0.646 |
| | Event recall | 0.548 | 0.581 | 0.571 | **0.637** | 0.586 | 0.568 |
| | Window F1 | 0.776 | 0.796 | 0.785 | **0.823** | 0.783 | 0.786 |

## 4. TUEV external test: Epileptiform only (TUEV labels no other group)

TUEV = 518 US recordings; only 2.4 h of their 149 h is labelled. Spikes + generalized discharges count as Epileptiform; PLED is scored separately.

### 4a. Without training on TUEV, all 518 recordings (1,294 events)

| Metric | baseline | hneg | baseline (60 Hz filter) | hneg (60 Hz filter) |
|---|---|---|---|---|
| Event recall | 0.133 | 0.091 | **0.183** | 0.163 |
| Event F1 | 0.218 | 0.159 | **0.285** | 0.263 |
| Event precision | **0.800** | 0.765 | 0.790 | 0.771 |
| Window F1 | 0.383 | 0.350 | **0.493** | 0.490 |
| PLED recall | 0.139 | 0.142 | 0.131 | **0.157** |
| False Epileptiform boxes per hour | 1.3 | 1.6 | **1.2** | 2.2 |

### 4b. TUEV test half: 80 recordings never trained on (505 events)

| Metric | baseline | hneg | **hneg + TUEV** | hneg + TUEV (filter)* |
|---|---|---|---|---|
| **Event recall** | 0.168 | 0.118 | **0.556** | 0.547 |
| Missed events (of 505) | 420 | 446 | **224** | 229 |
| **Event F1** | 0.260 | 0.196 | **0.590** | 0.587 |
| Event precision | **0.778** | 0.749 | 0.633 | 0.638 |
| **Window F1** | 0.461 | 0.437 | **0.912** | 0.910 |
| Window specificity | **0.997** | 0.994 | 0.966 | 0.978 |
| PLED recall | 0.115 | 0.113 | **0.410** | 0.397 |
| False Epileptiform boxes per hour | **1.9** | 2.5 | 11.8 | 11.8 |

\*Scored on the filtered TUEV images.

### 4c. Combined score: NMT test + TUEV test half pooled, Epileptiform only

| Model | Recall | Precision | **Event F1** | **Window F1** |
|---|---|---|---|---|
| baseline | 0.421 | **0.623** | 0.499 | 0.791 |
| hneg | 0.468 | 0.593 | 0.523 | 0.806 |
| **hneg + TUEV** | **0.494** | 0.583 | **0.533** | **0.817** |

NMT has about 20,500 of the roughly 21,000 events, so it dominates this score.

## 5. Neurologist check: 50-clip pack (23 clips returned: 14 events, 9 no event)

Threshold 0.15; clip 23 repeats clip 10.

| Reader / model | Events found (of 14) | Normal clips flagged (of 9) | Right group (of events found) |
|---|---|---|---|
| Original labels | 8 | **0** | – |
| baseline | 7 | 4 | 7/7 |
| **hneg** | **11** | 7 | 10/11 |
| hneg + TUEV | 8 | 5 | 7/8 |

Findings:
- **Original labels are incomplete.** The neurologist found events in unlabelled clips (clips 05, 09, 12, 22), so our measured precision is too low.
- **The merged model misses 2 events that hneg finds:** clip 10/23 (focal Epileptiform, T3) and clip 11 (slowing).
- **Every model misses** clips 16 and 17 (diffuse slowing, unlabelled) and clip 21 (posterior T5/O1).
- **Most false flags come from artifact.**

## 6. Recording level: normal vs abnormal (NMT-4K, 4,492 recordings, 1,161 abnormal)

| Method | AUROC | Sensitivity @ specificity 0.90 | Sensitivity @ specificity 0.95 |
|---|---|---|---|
| baseline detections per hour | 0.866 | 0.706 | 0.556 |
| hneg detections per hour | 0.861 | 0.671 | 0.528 |
| abshneg detections per hour | 0.831 | 0.587 | 0.469 |
| Logistic regression on hneg features | 0.880 | 0.712 | 0.604 |
| **Boosting on features of all 3 detectors** | **0.896** | **0.754** | **0.655** |

## 7. No-training add-ons: ensemble and thresholds (NMT 5-fold, mean)

Uses the saved test predictions of hneg and hneg + TUEV; each fold's thresholds are picked on the other 4 folds.

| Method | Event recall | Missed events | **Event F1** | **Window F1** | FA/h | TUEV event F1 |
|---|---|---|---|---|---|---|
| hneg + TUEV alone (@0.15) | 0.561 | 75,568 | 0.605 | 0.913 | 88 | **0.590** |
| Ensemble, union (@0.15) | **0.613** | **66,454** | 0.608 | 0.923 | 116 | 0.574 |
| Ensemble, averaged boxes (@0.15) | 0.557 | 76,097 | 0.613 | 0.915 | **75** | 0.533 |
| **Ensemble, averaged + threshold 0.13** | 0.587 | 71,019 | **0.616** | **0.926** | 90 | 0.559 |

- Best combo per group, event F1: Epileptiform 0.543, Slowing 0.516, Low Voltage 0.662.
- Tuned window threshold (0.03) raises window F1 but lowers window specificity (0.59 → 0.42).
- **Did not help:** joining boxes along the recording (event F1 falls to 0.48–0.51); a separate threshold per group (no gain over one threshold).

## 7b. Slowing split into focal (1–10 channels) and diffuse (11+), trained on hneg + TUEV data (scored with both merged back to Slowing)

| Metric | tuev (same data, 3 classes) | slowsplit (4 classes) |
|---|---|---|
| NMT event recall @0.15 | **0.561** | 0.541 |
| NMT missed events | **75,568** | 78,628 |
| NMT event F1 | **0.605** | 0.599 |
| NMT window F1 | **0.913** | 0.905 |
| Slowing event F1 / recall | **0.503** / **0.471** | 0.502 / 0.464 |
| Slowing window F1 | **0.732** | 0.730 |
| Epileptiform / Low Voltage event F1 | **0.530** / **0.648** | 0.526 / 0.638 |
| FA/hour (NMT-4K normal) | 88 | **74** |
| Recording AUROC | 0.856 | **0.857** |
| TUEV Epi event F1 | **0.590** | 0.575 |
| TUEV Epi window F1 | **0.912** | 0.909 |

Result: no gain; Slowing (the target) is unchanged and recall drops. Rejected. Source: `eval_slowsplit_folds.log`, `eval_slowsplit_ext.log`.

## 8. Bottom line

| Question | Answer |
|---|---|
| Best on NMT (F1) | Ensemble (averaged) + threshold 0.13: event F1 0.616, window F1 0.926. Single model: hneg + TUEV, 0.605 / 0.913 |
| Best recall on NMT | Ensemble (union): recall 0.613, 9,100 fewer misses than hneg + TUEV |
| Best on outside data | **hneg + TUEV**: TUEV event F1 0.59 vs 0.20, window F1 0.91 vs 0.44 |
| Best on neurologist clips (recall) | hneg: 11/14 vs 8/14 (small sample; recheck when the full sheet returns) |
| Did not help | confneg, abshneg (too many false alarms), 60 Hz-filtered TUEV training, joining boxes, per-group thresholds, Slowing focal/diffuse split |
| Next | Self-labelling; TUAB recording test; TUSL once access is granted |

Source logs:
- NMT: `eval_tuevnotch_folds.log`, `eval_confneg_folds.log`, `eval_abs_folds.log`
- TUEV: `eval_tuev.log`, `eval_tuev_notch.log`, `eval_tuevtrain_ext.log`, `eval_tuevnotch_ext.log`
- Neurologist pack: `score_neuro50_tuev.log`
- Ensemble / thresholds: `postproc_eval.log`
- Recording level: `rec_classifier.log`
