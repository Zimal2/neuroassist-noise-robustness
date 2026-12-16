"""
EEG EVENT DETECTION PIPELINE - PART 4: YOLO TRAINING
====================================================
Fixes applied vs. the previous version:

  1. NO GEOMETRIC AUGMENTATION (degrees/translate/scale/mosaic all OFF).
     Your first run collapsed to predicting only "Normal" (SW/SSW recall=0)
     because rotating/scaling/translating a waveform PLOT is physically
     meaningless - the event box gets warped along with the image, but the
     actual signal feature the box is supposed to contain doesn't move the
     same way a real photo's contents would. This actively confuses the
     model rather than helping it generalize.

  2. REAL save_dir TRACKING, not a guessed path.
     Ultralytics auto-increments run folders (train_yolov8s, train_yolov8s-2,
     ...) on every rerun. The previous version hardcoded the folder name
     without the suffix, so evaluate_model() silently loaded a STALE model
     from a past run after any rerun. Now train_model() returns the actual
     results.save_dir and every downstream function is passed that path
     directly - never reconstructed by hand.

  3. Pandas/numexpr import wrapped in the same try/except as the rest of
     plot_training_results(), so a NumPy2/pandas ABI mismatch on this
     machine can't crash the whole script after training+eval already
     succeeded.
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    print("❌ ultralytics not found!")
    print("Install with: pip install ultralytics")
    exit(1)

# =========================
# CONFIGURATION
# =========================

# =========================
# EXPERIMENT SELECTOR
# =========================
# Usage:  python trainYolo.py <experiment>
#
# RESULTS SO FAR (val / test mAP50 on the clean v2 eval split):
#   train_yolov8s-7            imgsz 640, aug in train   0.392 / 0.339
#   train_yolov8s_baseline_800 imgsz 800, aug in train   0.400 / 0.333
#     -> 800 gained on val but NOT on test. Resolution is not the bottleneck.
#        Reverted to 640, which is also ~25% faster.
#
# The real problem is overfitting: best epoch was 9 of 50 (and 14 of 50 at
# 640). Past ~epoch 10 the train losses keep falling while val box loss RISES.
# Both experiments below attack that, from opposite directions:
#
#   "originals_640"  - drop the 6,500 near-duplicate augmented copies from
#                      train (yolo_dataset_v3). Tests whether seeing each
#                      abnormal window 3x is what drives memorization.
#                      Risk: 34% less train data, and abnormal boxes drop ~2/3,
#                      which could hurt the rarer classes.
#   "strongaug_640"  - keep all the data (yolo_dataset_v2) but regularize
#                      harder via Ultralytics-level aug. Lower risk, attacks
#                      the same overfitting without discarding anything.
#
# NOTE ON imgsz: the 3080 has 10 GB. 800 fits at batch 16; 960 (~2.25x the
# activations of 640) will very likely OOM, forcing batch below 16 - the exact
# condition that made the 1280 runs diverge. Do not go past 800.
EXPERIMENTS = {
    "repro_640":     dict(imgsz=640, cls=0.5, data="yolo_dataset_v2/data.yaml", aug="mild"),
    "originals_640": dict(imgsz=640, cls=0.5, data="yolo_dataset_v3/data.yaml", aug="mild"),
    "strongaug_640": dict(imgsz=640, cls=0.5, data="yolo_dataset_v2/data.yaml", aug="strong"),
    # Same size and same proven "strong" preset as strongaug_640 - the ONLY
    # difference is that the copies in train are time-shifted re-cuts instead
    # of amplitude+noise duplicates. Clean single-variable ablation.
    "timeshift_640": dict(imgsz=640, cls=0.5, data="yolo_dataset_v4/data.yaml", aug="strong"),
    # Both copy sets together (25,735 train imgs, +34% over v2/v4). On test the
    # two methods came out level overall but helped DIFFERENT classes: shift
    # gained Delta Slow Wave +0.050, amplitude held Sharp Wave and Sharp and
    # Slow +0.045 each. They are different data, so use both.
    "combined_640": dict(imgsz=640, cls=0.5, data="yolo_dataset_v5/data.yaml", aug="strong"),
    # Identical to strongaug_640 in every respect - same ids, same labels, same
    # preset - EXCEPT the images are re-rendered with amplitude 150 -> 70 and a
    # 6-colour channel cycle, so traces no longer overlap. First experiment to
    # change what the model actually SEES rather than how it studies it.
    "render_640":   dict(imgsz=640, cls=0.5, data="yolo_dataset_v6/data.yaml", aug="strong"),
    # Both below target LOCALISATION, which the inference run diagnosed as the
    # real failure: the model predicts 1,901 boxes against 1,641 real events -
    # roughly the right COUNT, in the wrong PLACE.
    #
    # render_800: imgsz 800 on the clean v6 render. baseline_800 failed earlier,
    # but that was on the OVERLAPPING render where extra pixels only resolved
    # more scribble. With separated traces, resolution should now buy boundary
    # precision. Confounded negative, worth re-testing.
    "render_800":   dict(imgsz=800, cls=0.5, data="yolo_dataset_v6/data.yaml", aug="strong"),
    # boxloss_640: box loss weight 7.5 -> 10.0, i.e. weight box regression more
    # heavily against classification. Classification is already near-perfect
    # (the confusion matrix shows almost no inter-class error), so the capacity
    # is better spent on coordinates.
    "boxloss_640":  dict(imgsz=640, cls=0.5, data="yolo_dataset_v6/data.yaml", aug="strong", box=10.0),
    "cls_640":       dict(imgsz=640, cls=0.8, data="yolo_dataset_v2/data.yaml", aug="mild"),
    # kept for reference; do not re-run, no test-set gain
    "baseline_800":  dict(imgsz=800, cls=0.5, data="yolo_dataset_v2/data.yaml", aug="mild"),
}

# =========================
# PATIENT-WISE CROSS-VALIDATION  (patient_cv0 .. patient_cv4)
# =========================
# Every experiment above uses a WINDOW-level split, where windows from the same
# recording appear in both train and test (857 of 861 test files are also in
# train; 30% of test windows have their immediate neighbour in train). Those
# numbers are therefore optimistic.
#
# These five runs use yolo_dataset_v7_fold{k}, built by
# `python datasetPrep.py v7 --fold k`, where the split is by RECORDING, so no
# patient is ever in two splits. Each fold is test exactly once, and the result
# is reported as mean +- std across the five (see aggregate_cv.py).
#
# Dataset v7 also carries the CLASS-AWARE augmentation from
# make_classaware_aug.py: copies per window are driven by the rarest class
# present (x2 common .. x8 Polyspike) rather than a uniform x2, which pulls the
# box imbalance from 36.6:1 down to 12.5:1.
#
# Config is otherwise the winning render_640 recipe (v6 render, strong preset,
# imgsz 640) so the ONLY differences from that run are the split protocol and
# the augmentation scheme.
#
# NOTE: these numbers are NOT comparable to the window-level ones above. They
# answer a harder question - "does this work on a patient never seen before" -
# and should be expected to come out lower. Report both.
N_CV_FOLDS = 5
for _k in range(N_CV_FOLDS):
    EXPERIMENTS[f"patient_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_v7_fold{_k}/data.yaml",
        aug="strong",
    )

# ---- CONTROL: isolates the split protocol from the augmentation scheme ----
# patient_cv0 changed TWO things at once vs render_640: the patient-wise split
# AND the class-aware augmentation. This run is patient-wise fold 0 on the v6
# dataset, i.e. the OLD uniform x2 augmentation, so the only difference from
# patient_cv0 is the augmentation scheme.
#
# Why it matters: on folds 0-2 the classes with few source recordings collapsed
# (Sharp Wave AP50 ~0.002 from 7 recordings, Polyspike 0 from 1). The x6/x8
# class-aware copies all come from those same few recordings - 815 boxes per
# recording for Sharp Wave against 156 for Spike and Wave - so the augmentation
# may be deepening the patient-overfitting rather than relieving it.
#
#   control_cv0 ~= patient_cv0  -> the SPLIT caused the collapse, aug is neutral
#   control_cv0 >  patient_cv0  -> the class-aware aug is actively harmful
#
# Build its dataset first:  python datasetPrep.py v6 --fold 0
EXPERIMENTS["control_cv0"] = dict(
    imgsz=640, cls=0.5,
    data="yolo_dataset_v6_fold0/data.yaml",
    aug="strong",
)

# ---- MERGED CORPUS: NMT_events + NMT-4K, recording-wise 5-fold ----
# Same recipe as patient_cv* (v6 render style, strong preset, imgsz 640,
# class-aware augmentation), run on the merged corpus built by
# build_merged_dataset.py + make_merged_classaware_aug.py.
#
# What changed vs patient_cv*:
#   corpus       1,060 -> 5,430 recordings; 113 -> 1,189 annotated
#   Sharp Wave   11 -> 150 recordings (the class that scored AP50 0.001)
#   Polyspike     3 ->  21 recordings, and now present in ALL five folds
#   images       rendered natively at 640 instead of 1280-downscaled-to-640
#
# What did NOT change: window length, channel layout, box geometry, the
# class-aware copy counts, the in-frame guard, and the split protocol.
for _k in range(N_CV_FOLDS):
    EXPERIMENTS[f"merged_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_merged_fold{_k}/data.yaml",
        aug="strong",
        # batch/workers: WORKERS=4 starved the GPU on this corpus (~30% util,
        # 18.6 img/s). 32/12 measured 35 img/s on the same box.
        batch=32, workers=12,
        # epochs 25 -> 12: the 25/patience-10 recipe was tuned on 12,735 train
        # images. This corpus has ~88k, so an epoch is ~7x more gradient steps
        # and the epoch-9-14 peak scales down accordingly. 12/4 keeps the useful
        # region and brings a 108 h five-fold run to roughly 40 h.
        epochs=12, patience=4,
    )
    # control: same fold, originals only, to separate corpus size from the
    # class-aware augmentation exactly as control_cv0 did for the old corpus
    EXPERIMENTS[f"merged_noaug_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_merged_fold{_k}_noaug/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )
    # Identical recipe on the corpus with the 244 clipped mh_* recordings
    # removed (filter_clipped_recordings.py). Those recordings' CSVs annotate a
    # session several times longer than the EDF we hold, and the EDF is a clip
    # from an unknown point in it - so every box on them is displaced. This is
    # the single-variable test of what that noise was costing: -14.1% of
    # original boxes, -9,566 augmented copies, and no class newly falling below
    # the 30-recording threshold.
    EXPERIMENTS[f"merged_clean_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_merged_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )
    # 4-SECOND, 3-CLASS CORPUS (2026-08-15 rebuild).
    # Three changes vs merged_clean_cv*, so this is NOT single-variable against
    # it - it is a new baseline:
    #   * 10 s -> 4 s windows. The median 1.7 s event was 17% of image width
    #     (~110 px); at 4 s it is 43%, out of small-object territory.
    #   * 17 fine classes collapsed to Epileptiform / Slowing / Low Voltage, all
    #     with 80+ test recordings instead of 2-41.
    #   * annotation clock and label-routing fixes: midnight wrap (880 events
    #     that were silently dropped) and 2,066 recovered rows.
    # 138k train images vs ~88k, so epochs stay at 12; no augmented copies exist
    # for this corpus yet, which is why there is no _noaug control here.
    EXPERIMENTS[f"merged4s_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_merged4s_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )
    # V2 RENDER (2026-09-01): identical to merged4s_cv{k} in EVERY respect -
    # same windows, same fold assignment, same hyperparameters - except the
    # images. Two render changes, both aimed at focal recall (0.388 vs 0.586
    # for generalized, ~24,000 missed events):
    #   * joint amplitude scaling. Per-channel z-scoring divided each channel by
    #     its own std, so a focal channel standing out at 1.45x the median
    #     (p90 2.58x) was flattened to 1.0x - the defining cue deleted before
    #     YOLO saw it. Generalized events sit at 1.05x and are unaffected.
    #   * A1/A2 dropped. Reference electrodes, named in 0 of ~1,164,000
    #     annotation rows, yet occupying 9.5% of every image at the top - where
    #     focal recall is worst (recall vs channel position r = -0.836).
    # Baseline to beat: fold 4 test mAP50 0.4079, mAP50-95 0.2730.
    EXPERIMENTS[f"merged4s_v2_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_merged4s_v2_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )
    # IMGSZ 960 RE-TEST (2026-09-24). SS 0 lists imgsz as CONTESTED, not settled:
    # imgsz 800 was tried on the 10 s 5-class corpus and 1280 at batch 4-6, i.e.
    # inside the regime where batch < 16 diverges on its own (SS 10.9). Both are
    # confounded. This runs 960 at batch 32 - batch, data, schedule and seeds all
    # identical to merged4s_cv{k} - so imgsz is the only variable. 960 at batch 32
    # is ~14 GB of the 24 GB card. workers 8 not 12: more RAM per worker at 960,
    # and this machine has a RAM fault (SS 6.2h). Workers cannot affect results.
    # Predicted to FAIL by SS 0 argument (b): focal boxes are all ~30 px yet their
    # recall varies 7x, so resolution cannot be the whole story. Run it to close
    # the entry either way.
    for _sd in (0, 101, 202):
        _in = f"merged4s_960_cv{_k}" if _sd == 0 else f"merged4s_960_s{_sd}_cv{_k}"
        EXPERIMENTS[_in] = dict(
            imgsz=960, cls=0.5, seed=_sd,
            data=f"yolo_dataset_merged4s_clean_fold{_k}/data.yaml",
            aug="strong",
            batch=32, workers=8, epochs=12, patience=4,
        )
    # BIPOLAR MONTAGE (2026-09-24). Longitudinal bipolar ("double banana"),
    # 18 derivations. Never tried; the top untried idea in SS 11 / HANDOFF.
    # Clinicians localise spikes by the phase reversal a bipolar chain shows,
    # which the referential montage hides. Same windows, fold assignment, and
    # labels in class/time as merged4s_cv{k} (built with the frozen pre-fix
    # parser); per-channel scaling unchanged. Only the montage differs, so
    # compare on TEMPORAL detection F1 - box heights are defined differently,
    # which makes 2-D mAP50 only indicative. 3 seeds against the 3-seed
    # baseline; bar +0.020 detection F1 (SS 6.2j).
    for _sd in (0, 101, 202):
        _bn = f"merged4s_bip_cv{_k}" if _sd == 0 else f"merged4s_bip_s{_sd}_cv{_k}"
        EXPERIMENTS[_bn] = dict(
            imgsz=640, cls=0.5, seed=_sd,
            data=f"yolo_dataset_merged4s_bipolar_clean_fold{_k}/data.yaml",
            aug="strong",
            batch=32, workers=12, epochs=12, patience=4,
        )
    # V2 SEED REPEATS (2026-09-24). SS 6.2j retracted v2's +0.016 mAP50 as a
    # single run at 1.3 sd - indistinguishable from seed noise. Two more seeds
    # settle it against the 3-seed baseline (0.408/0.401/0.384). Identical to
    # merged4s_v2_cv{k} except the RNG seed; same images, same recipe.
    for _s in (101, 202):
        EXPERIMENTS[f"merged4s_v2_s{_s}_cv{_k}"] = dict(
            imgsz=640, cls=0.5, seed=_s,
            data=f"yolo_dataset_merged4s_v2_clean_fold{_k}/data.yaml",
            aug="strong",
            batch=32, workers=12, epochs=12, patience=4,
        )
    # V3: de-confounds V2. A1/A2 dropped, but the ORIGINAL per-channel
    # amplitude scaling retained. v2 bundled A1/A2 removal WITH joint scaling
    # and gained +0.016 mAP50 while focal recall moved -0.009 - so the
    # amplitude hypothesis that motivated joint scaling failed, and the gain is
    # unattributed. If v3 reproduces ~0.424, joint scaling contributed nothing
    # and should be reverted (it also puts 45.5% of channels past the 1.9-sigma
    # overlap point). Also serves as the seed-repeat that +0.016 needs.
    EXPERIMENTS[f"merged4s_v3_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_merged4s_v3_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )
    # 1-CLASS: every box relabelled to a single "Event" class. Same images, same
    # split, same recipe. Motivation: class-agnostic scoring of the 3-class model
    # already gives event F1 0.598 vs 0.537 class-aware (+0.061), and SS 0 records
    # only 2-5% of class-to-class confusion is available anyway. A detector that
    # is not splitting capacity three ways should detect better still. Typing is
    # kept by running the existing 3-class model alongside (88.3% accurate on
    # events it locates).
    EXPERIMENTS[f"merged4s_1c_cv{_k}"] = dict(
        imgsz=640, cls=0.5, single_cls=True,
        data=f"yolo_dataset_merged4s_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )
    # yolov8m AT BATCH 32 - the fair re-test. Everything else identical to
    # merged4s_cv{k}; only the backbone changes. Baseline to beat: 0.4079.
    EXPERIMENTS[f"merged4s_m_cv{_k}"] = dict(
        imgsz=640, cls=0.5, model="yolov8m",
        data=f"yolo_dataset_merged4s_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )
    # LONG-SCHEDULE PAIR (2026-09-10). Purpose: verify the 6.2g verdict
    # ("model size is not a lever") start to finish, on a schedule long enough
    # that neither model is stopped before its curve has clearly turned over.
    #
    # WHY BOTH MODELS ARE RE-RUN rather than just extending yolov8m:
    # ultralytics' LR decay is lf(x) = (1 - x/epochs)*(1-lrf) + lrf, a function
    # of `epochs`. A 25-epoch run therefore decays LR more slowly than a
    # 12-epoch run at every point - it is a DIFFERENT recipe, not the same one
    # run for longer. Comparing a 25-epoch yolov8m against the existing
    # 12-epoch yolov8s would confound backbone size with LR schedule. Both are
    # run at epochs=25 so the schedule is shared and the only difference between
    # them remains the backbone.
    #
    # patience=0 disables EarlyStopping, so both curves run the full 25 epochs
    # and can be compared epoch by epoch instead of stopping at different points
    # (the 12-epoch pair stopped at 9 and 10).
    #
    # NOTE: close_mosaic=10 is unchanged and literally the same setting, but it
    # means "mosaic off for the final 10 epochs" - so at epochs=25 mosaic is ON
    # for epochs 1-15, where at epochs=12 it was on for epochs 1-2 only. Both
    # models get this identically. Absolute numbers here are therefore NOT
    # directly comparable to the 12-epoch runs (0.4079 / 0.4128); only the
    # within-pair delta is.
    EXPERIMENTS["merged4s_long_s_cv4"] = dict(
        imgsz=640, cls=0.5, model="yolov8s",
        data="yolo_dataset_merged4s_clean_fold4/data.yaml",
        aug="strong",
        batch=32, workers=8, epochs=25, patience=0,
    )
    EXPERIMENTS["merged4s_long_m_cv4"] = dict(
        imgsz=640, cls=0.5, model="yolov8m",
        data="yolo_dataset_merged4s_clean_fold4/data.yaml",
        aug="strong",
        batch=32, workers=8, epochs=25, patience=0,
    )
    # MULTI-SEED ENSEMBLE members. Identical to merged4s_cv{k} in every respect
    # except the RNG seed. Ensembling ACROSS FOLDS is leakage (SS 0) - ensembling
    # seeds WITHIN a fold is not, because every member saw exactly the same
    # training recordings and none saw the test ones. Notes rate this the one
    # well-established technique never tried here (+2-5%).
    for _s in (101, 202):
        EXPERIMENTS[f"merged4s_s{_s}_cv{_k}"] = dict(
            imgsz=640, cls=0.5, seed=_s,
            data=f"yolo_dataset_merged4s_clean_fold{_k}/data.yaml",
            aug="strong",
            batch=32, workers=12, epochs=12, patience=4,
        )
    # 2-SECOND WINDOWS. Single variable vs merged4s_cv{k}: WINDOW_SEC only.
    # Leednet reports 2 s optimal, NeuroAssist uses 2 s; 10s->4s was tested,
    # 4s->2s never was. Three seeds because the measured noise floor is
    # sd 0.012 mAP50 - a single run cannot distinguish anything below +0.025.
    for _sd in (0, 101, 202):
        _nm = f"merged2s_cv{_k}" if _sd == 0 else f"merged2s_s{_sd}_cv{_k}"
        EXPERIMENTS[_nm] = dict(
            imgsz=640, cls=0.5, seed=_sd,
            data=f"yolo_dataset_merged4s_2s_clean_fold{_k}/data.yaml",
            aug="strong",
            batch=32, workers=12, epochs=12, patience=4,
        )
    # NEGATIVE-SET ABLATION (2026-09-21). Tests whether windows from recordings
    # NOBODY EVER READ are supplying false background gradients and suppressing
    # detections. Measured exposure (verify_negative_set_results.json):
    #   * 4,267 of 5,456 recordings have no CSV; build_merged_dataset.py gives
    #     them _events=[] and keep_normal() renders 10% of their windows.
    #   * they are 47.9% of the corpus and 82.9% of ALL background windows.
    #   * of 24 old-campaign "normal" recordings NMT-4K later read, 21 (88%)
    #     carried kept-class events.
    # Motivated by miss_anatomy.py: 47.9% of misses are boxes the model already
    # proposed but scored below threshold - a suppression signature, not a
    # perception failure.
    #
    # train = annotated recordings only (67,742 images vs 139,628).
    # val and test are the UNFILTERED baseline splits, so the only variable is
    # which windows are trained on, and so the numbers stay comparable to the
    # existing fold-4 three-seed baseline (detection F1 0.616/0.599/0.598).
    #
    # epochs=25, patience=0 is a STEP MATCH, not a longer schedule: filtered
    # train is 51.5% the size, so 25 epochs = 52,900 optimizer steps against the
    # baseline's 52,356 at 12. Running 12 here would halve the updates and
    # confound "fewer false negatives" with "less training".
    for _sd in (0, 101, 202):
        _nn = f"merged4s_noneg_cv{_k}" if _sd == 0 else f"merged4s_noneg_s{_sd}_cv{_k}"
        EXPERIMENTS[_nn] = dict(
            imgsz=640, cls=0.5, seed=_sd,
            data=f"yolo_dataset_merged4s_noneg_clean_fold{_k}/data.yaml",
            aug="strong",
            # EEG_NONEG_EPOCHS (2026-11-28): the new data keeps 52.8-54.0% of
            # train, so the step match is 12/0.53 = 23 epochs, not 25.
            batch=32, workers=12, epochs=int(os.environ.get("EEG_NONEG_EPOCHS", 25)), patience=0,
        )
    # NEGATIVE-SET DOSE RESPONSE (2026-09-22). Middle point between the
    # baseline (100% of never-read recordings) and merged4s_noneg_cv{k} (0%).
    # The 0% arm gains +0.036 annotated detection F1 but more than doubles
    # firing on never-read recordings (6.9 -> 15.7 per hour, audit_fullview.log),
    # and no metric can say whether those firings are events - score says
    # FP-like, geometry says TP-like. If a partial dose keeps the annotated
    # gain while firing far less, it dominates both ends.
    #
    # Retention, not loss weight: ultralytics has no per-sample background
    # weight, so reducing background gradient means patching the TAL assigner.
    # A recording kept at 25% contributes a quarter of the gradient instead.
    #
    # 19 epochs / patience 0 is the step match: 86,140 train images give 51,129
    # steps against the baseline's 52,356 at 12 epochs on 139,628.
    for _sd in (0, 101, 202):
        _pn = f"merged4s_pneg25_cv{_k}" if _sd == 0 else f"merged4s_pneg25_s{_sd}_cv{_k}"
        EXPERIMENTS[_pn] = dict(
            imgsz=640, cls=0.5, seed=_sd,
            data=f"yolo_dataset_merged4s_pneg25_clean_fold{_k}/data.yaml",
            aug="strong",
            batch=32, workers=12, epochs=19, patience=0,
        )
    # ABLATION A2: identical to merged4s_cv{k} except the 5 fine classes are
    # restored. Same images, same fold assignment, same recipe - so the delta
    # against merged4s_cv{k} is attributable to the class grouping alone.
    EXPERIMENTS[f"merged4s5c_cv{_k}"] = dict(
        imgsz=640, cls=0.5,
        data=f"yolo_dataset_merged4s_5c_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=12, patience=4,
    )

# HARD-NEGATIVE MINING (2026-11-29, new data version). No-neg + the never-read
# windows (NMT-4K normal-read recordings only) that the fold's own no-neg model
# fires on at >= 0.25 (mine_hard_negatives.py), as empty-label images. SpikeNet2
# did this to cut false positives 52 -> 9 per hour. 'hnegart' also adds windows
# overlapping CSV 'Artifacts' annotations as negatives (fold 4 screen).
# Epochs: step match to the baseline, per fold, from hneg_epochs.json
# (prep_fold_hneg.py); patience 0 like no-neg.
import json
_HE = json.load(open("hneg_epochs.json")) if os.path.exists("hneg_epochs.json") else {}
for _k in range(N_CV_FOLDS):
    for _arm in ("hneg", "hnegart", "hneg2"):
        for _sd in (0, 101, 202):
            _hn = f"merged4s_{_arm}_cv{_k}" if _sd == 0 else f"merged4s_{_arm}_s{_sd}_cv{_k}"
            EXPERIMENTS[_hn] = dict(
                imgsz=640, cls=0.5, seed=_sd,
                data=f"yolo_dataset_merged4s_{_arm}_clean_fold{_k}/data.yaml",
                aug="strong",
                batch=32, workers=12, epochs=_HE.get(f"{_arm}_cv{_k}", 21), patience=0,
            )

# ABSOLUTE-AMPLITUDE arm (2026-12-02): the hneg recipe and data, images rendered
# with build_merged_dataset.py --absamp (one fixed amplitude divisor). Same epochs
# as hneg per fold (hneg_epochs.json "hneg_cv{k}").
for _k in range(N_CV_FOLDS):
    for _sd in (0, 101, 202):
        _hn = f"merged4s_abshneg_cv{_k}" if _sd == 0 else f"merged4s_abshneg_s{_sd}_cv{_k}"
        EXPERIMENTS[_hn] = dict(
            imgsz=640, cls=0.5, seed=_sd,
            data=f"yolo_dataset_merged4s_abshneg_clean_fold{_k}/data.yaml",
            aug="strong",
            batch=32, workers=12, epochs=_HE.get(f"hneg_cv{_k}", 21), patience=0,
        )

# confneg (2026-12-08, separate experiment): hneg train minus uncertain windows
# of annotated recordings (prep_fold_confneg.py); same recipe/epochs as hneg.
for _k in range(N_CV_FOLDS):
    EXPERIMENTS[f"merged4s_confneg_cv{_k}"] = dict(
        imgsz=640, cls=0.5, seed=0,
        data=f"yolo_dataset_merged4s_confneg_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=_HE.get(f"hneg_cv{_k}", 21), patience=0,
    )

# tuev (2026-12-09, separate experiment): hneg train + TUEV train-subset windows
# x3 (prep_fold_tuev.py); same recipe/epochs as hneg.
for _k in range(N_CV_FOLDS):
    EXPERIMENTS[f"merged4s_tuev_cv{_k}"] = dict(
        imgsz=640, cls=0.5, seed=0,
        data=f"yolo_dataset_merged4s_tuev_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=_HE.get(f"hneg_cv{_k}", 21), patience=0,
    )

# tuevnotch (2026-12-10, separate experiment): as tuev but the TUEV windows come
# from the 60 Hz notch render (prep_fold_tuevnotch.py); same recipe/epochs as hneg.
for _k in range(N_CV_FOLDS):
    EXPERIMENTS[f"merged4s_tuevnotch_cv{_k}"] = dict(
        imgsz=640, cls=0.5, seed=0,
        data=f"yolo_dataset_merged4s_tuevnotch_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=_HE.get(f"hneg_cv{_k}", 21), patience=0,
    )

# slowsplit (2026-12-12, separate experiment): tuev data with Slowing split into
# focal (<=10 ch, class 1) and diffuse (class 3) - prep_fold_slowsplit.py; 4 classes;
# same recipe/epochs as hneg/tuev. Scored merged back to 3 groups (infer_slowsplit.py).
for _k in range(N_CV_FOLDS):
    EXPERIMENTS[f"merged4s_slowsplit_cv{_k}"] = dict(
        imgsz=640, cls=0.5, seed=0,
        data=f"yolo_dataset_merged4s_slowsplit_clean_fold{_k}/data.yaml",
        aug="strong",
        batch=32, workers=12, epochs=_HE.get(f"hneg_cv{_k}", 21), patience=0,
    )

EXPERIMENT = sys.argv[1] if len(sys.argv) > 1 else "originals_640"
if EXPERIMENT not in EXPERIMENTS:
    raise SystemExit(f"Unknown experiment {EXPERIMENT!r}. "
                     f"Choose one of: {', '.join(EXPERIMENTS)}")

_exp = EXPERIMENTS[EXPERIMENT]

DATASET_CONFIG = _exp["data"]

# yolov8m "underperformed at every size tried" - but that test ran on the old
# 10 GB GPU at batch <= 4-6, i.e. inside the regime where batch < 16 diverges on
# its own. On 24 GB it can be tested fairly. Per-experiment override:
MODEL_SIZE = _exp.get("model", "yolov8s")

# 50 epochs was ~3.5 h of pure waste: the peak is consistently epoch 9-14 and
# val box loss climbs after that. 25/10 keeps the whole useful region and
# turns a 5.3 h run into ~2 h, so several experiments fit in a day.
TRAINING_EPOCHS = _exp.get("epochs", 25)
BATCH_SIZE = _exp.get("batch", 16)   # do NOT go below 16 - batch 4 diverges from epoch 1
IMAGE_SIZE = _exp["imgsz"]
CLS_WEIGHT = _exp["cls"]
BOX_WEIGHT = _exp.get("box", 7.5)   # 7.5 is the Ultralytics default
PATIENCE = _exp.get("patience", 10)

DEVICE = 0
# WORKERS 4 was fine for the 12.7k-image corpus. On the merged corpus it is the
# bottleneck: with the page cache warm, GPU utilisation sat at ~30% and training
# ran at 1.16 it/s because four workers could not feed the batch (mosaic loads
# 4 images per sample). This box has 16 cores. Per-experiment so the older runs
# keep their exact recipe.
WORKERS = _exp.get("workers", 4)
# 2026-11-27: EEG_TRAIN_WORKERS overrides the loader worker count only (not
# batch/lr/epochs). The rebuild sets 8: fold-0 with 12 workers hit 30 GB and
# was killed by systemd-oomd on this 46 GB host. Changes throughput, not recipe.
if os.environ.get("EEG_TRAIN_WORKERS"):
    WORKERS = int(os.environ["EEG_TRAIN_WORKERS"])

PROJECT_DIR = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"

# --- Augmentation: these exact values produced the best run to date ---
# (train_yolov8s-7: val P=0.483 R=0.472 mAP50=0.405)
#
# Do NOT set these all to zero. That was tried in train_yolov8s-6 and caused
# severe overfitting - val mAP50 collapsed to 0.126 after epoch 1 while
# training loss kept falling. Mild geometric jitter has to stay on.
#
# Rotation and flips remain off on principle: rotating a time-axis plot is
# meaningless, vertical flip inverts channel order, horizontal flip reverses
# time. Those three are genuinely wrong, not just unhelpful.
AUG_PRESETS = {
    # Exactly what produced the best run to date (train_yolov8s-7).
    "mild": {
        "hsv_h": 0,
        "hsv_s": 0,
        "hsv_v": 0.1,        # brightness jitter only - doesn't move pixels or labels
        "degrees": 0,        # OFF - rotation is meaningless for a time-axis plot
        "translate": 0.05,
        "scale": 0.1,
        "flipud": 0,         # OFF - would invert channel order
        "fliplr": 0,         # OFF - would reverse time direction
        "perspective": 0.0,
        "mosaic": 0.1,
    },
    # Same knobs, turned up to regularize against the epoch-10 overfitting.
    # Rotation and flips stay at 0 - those are physically wrong for a
    # time-axis plot, not merely unhelpful, so they are never a tuning knob.
    # mosaic is the strongest regularizer here; close_mosaic disables it for
    # the final epochs so the model finishes on undistorted images.
    "strong": {
        "hsv_h": 0,
        "hsv_s": 0,
        "hsv_v": 0.2,
        "degrees": 0,
        "translate": 0.10,
        "scale": 0.20,
        "flipud": 0,
        "fliplr": 0,
        "perspective": 0.0,
        "mosaic": 0.50,
    },
}

AUGMENTATION_PARAMS = AUG_PRESETS[_exp["aug"]]

# =========================
# LOAD CLASS STATISTICS (informational only - see note below)
# =========================

print("📊 Loading dataset info...")

# These two pickles are LEGACY and purely informational - they feed only the
# class-statistics table printed below, never model.train(). They also describe
# the superseded 5-class / 10 s corpus (18,193 windows), not whatever fold is
# actually being trained, so the table has been misleading for a while.
#
# They are now loaded defensively because they SEGFAULT the interpreter on this
# machine: `from ultralytics import YOLO` followed by `pickle.load` on these
# files crashes ~80% of the time (numpy ABI mismatch - they were written under
# an older numpy than the one torch now pulls in). A hard crash here killed five
# training launches before the cause was found. Nothing of value is lost if they
# fail to load.
# DISABLED, not merely guarded: loading these SEGFAULTS the interpreter, and a
# segfault is not a Python exception - try/except cannot catch it. The crash is
# reproducible ~80% of runs as `from ultralytics import YOLO` followed by
# pickle.load on these files (numpy ABI mismatch: written under an older numpy
# than the one torch now pulls in). It killed five training launches with a
# zero-byte log before the cause was found.
#
# Nothing is lost. Both pickles are LEGACY and purely informational - they feed
# only the class-statistics table below, never model.train(), and they describe
# the superseded 5-class / 10 s corpus (18,193 windows) rather than the fold
# actually being trained. Set EEG_LEGACY_STATS=1 to re-enable at your own risk.
CLASS_MAP, annotations = None, None
if os.environ.get("EEG_LEGACY_STATS") == "1":
    with open("eeg_data/class_mapping.pkl", "rb") as f:
        CLASS_MAP = pickle.load(f)
    with open("eeg_data/annotations.pkl", "rb") as f:
        annotations = pickle.load(f)
    print(f"✓ {len(CLASS_MAP)} classes")
    print(f"✓ {len(annotations)} windows")
else:
    print("✓ legacy stats pickles skipped (they segfault; informational only)")

def calculate_class_weights():
    """
    Informational only - NOT passed into model.train(), since Ultralytics'
    detection loss doesn't expose a clean class_weights parameter the way
    a classifier's loss does. Printed here purely so you can see the raw
    imbalance; actual balancing is handled upstream via Normal-window
    subsampling + abnormal-window augmentation in Part 2.
    """
    class_counts = {label: 0 for label in CLASS_MAP}
    for ann in annotations:
        for event in ann["events"]:
            label = event["label"]
            if label in class_counts:
                class_counts[label] += 1

    total = sum(class_counts.values())
    weights = {}
    for label, count in class_counts.items():
        weights[label] = total / (len(CLASS_MAP) * count) if count > 0 else 1.0

    return class_counts, weights

if CLASS_MAP is not None and annotations is not None:
    class_counts, class_weights = calculate_class_weights()
    print("\n📈 CLASS STATISTICS (informational only, not used by training)")
    print("-" * 70)
    print(f"{'Class':<30} {'Count':>8} {'Weight':>8}")
    print("-" * 70)
    for label, class_id in sorted(CLASS_MAP.items(), key=lambda x: x[1]):
        count = class_counts[label]
        weight = class_weights[label]
        print(f"{label:<30} {count:>8d} {weight:>8.3f}")

# =========================
# TRAINING FUNCTION
# =========================

def train_model():
    """Train YOLOv8 model on EEG data. Returns the actual save_dir Path
    Ultralytics used (may have an auto-incremented suffix like '-2')."""

    print("\n" + "="*70)
    print("YOLO TRAINING")
    print("="*70 + "\n")

    if not os.path.exists(DATASET_CONFIG):
        print(f"❌ {DATASET_CONFIG} not found!")
        print("Run Part 3 first: python eeg_pipeline_3_dataset_prep.py")
        return None

    print(f"📋 Loading model: {MODEL_SIZE}")
    model = YOLO(f"{MODEL_SIZE}.pt")

    print(f"🚀 Starting training...\n")

    results = model.train(
        data=DATASET_CONFIG,
        epochs=TRAINING_EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        device=DEVICE,
        workers=WORKERS,
        save=True,
        save_period=10,

        hsv_h=AUGMENTATION_PARAMS["hsv_h"],
        hsv_s=AUGMENTATION_PARAMS["hsv_s"],
        hsv_v=AUGMENTATION_PARAMS["hsv_v"],
        degrees=AUGMENTATION_PARAMS["degrees"],
        translate=AUGMENTATION_PARAMS["translate"],
        scale=AUGMENTATION_PARAMS["scale"],
        flipud=AUGMENTATION_PARAMS["flipud"],
        fliplr=AUGMENTATION_PARAMS["fliplr"],
        mosaic=AUGMENTATION_PARAMS["mosaic"],

        close_mosaic=10,
        single_cls=_exp.get("single_cls", False),
        seed=_exp.get("seed", 0),

        optimizer="auto",
        weight_decay=1e-3,
        warmup_epochs=3,
        warmup_momentum=0.8,

        # Raising cls pushes harder on the foreground/background BCE term.
        # Justification: the confusion matrix shows ~0 inter-class confusion
        # but 35-39% of Delta / Spike-and-Wave predictions land on true
        # background, so the classification head's problem is "should I fire
        # at all", not "which class".
        cls=CLS_WEIGHT,
        box=BOX_WEIGHT,

        val=True,

        iou=0.6,   # NMS IoU used during validation, not the assigner threshold

        project=PROJECT_DIR,
        name=f"train_{MODEL_SIZE}_{EXPERIMENT}",
        verbose=True,
    )

    # results.save_dir is the ACTUAL folder used (handles auto-increment
    # suffixes like train_yolov8s-2 automatically) - always use this,
    # never reconstruct the path by hand.
    save_dir = str(results.save_dir)
    print(f"\n✓ Training run saved to: {save_dir}")
    return save_dir

# =========================
# EVALUATION FUNCTION
# =========================

def evaluate_model(save_dir):
    """Evaluate the model that was JUST trained, using the real save_dir
    passed in from train_model() - not a guessed/hardcoded path."""

    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70 + "\n")

    if save_dir is None:
        print("❌ No save_dir provided (training may have failed) - skipping evaluation")
        return None, None

    best_model_path = os.path.join(save_dir, "weights", "best.pt")

    if not os.path.exists(best_model_path):
        print(f"❌ Best model not found at {best_model_path}")
        return None, None

    print(f"📂 Loading best model: {best_model_path}\n")
    model = YOLO(best_model_path)

    print("📊 Validating on validation set...")
    val_results = model.val(
        data=DATASET_CONFIG,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
       
        iou=0.6,
        verbose=True
    )

    print("\n📊 Testing on test set...")
    test_results = model.val(
        data=DATASET_CONFIG,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
       
        iou=0.6,
        split="test",
        verbose=True
    )

    return val_results, test_results

# =========================
# VISUALIZATION
# =========================

def plot_training_results(save_dir):
    """Plot training curves from results.csv. Wrapped fully in try/except
    so a pandas/numexpr NumPy2 ABI issue on this machine can't crash the
    script after training+eval already completed successfully."""

    print("\n📉 Generating training plots...")

    if save_dir is None:
        print("⚠️  No save_dir available - skipping plots")
        return

    try:
        import matplotlib.pyplot as plt
        import pandas as pd

        results_path = os.path.join(save_dir, "results.csv")

        if not os.path.exists(results_path):
            print(f"⚠️  {results_path} not found - skipping plots")
            return

        df = pd.read_csv(results_path)
        df.columns = [c.strip() for c in df.columns]  # Ultralytics csv has leading spaces

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # Ultralytics' actual column names (not the generic guesses from before)
        loss_cols = [c for c in ["train/box_loss", "train/cls_loss", "train/dfl_loss"] if c in df.columns]
        for c in loss_cols:
            axes[0, 0].plot(df[c], label=c)
        axes[0, 0].set_title("Training Losses")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        map_col = next((c for c in df.columns if "mAP50" in c and "95" not in c), None)
        if map_col:
            axes[0, 1].plot(df[map_col], label=map_col)
            axes[0, 1].set_title("mAP50")
            axes[0, 1].set_xlabel("Epoch")
            axes[0, 1].legend()
            axes[0, 1].grid(True)

        p_col = next((c for c in df.columns if "precision" in c.lower()), None)
        r_col = next((c for c in df.columns if "recall" in c.lower()), None)
        if p_col:
            axes[1, 0].plot(df[p_col], label="Precision")
        if r_col:
            axes[1, 0].plot(df[r_col], label="Recall")
        if p_col or r_col:
            axes[1, 0].set_title("Precision & Recall")
            axes[1, 0].set_xlabel("Epoch")
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        axes[1, 1].axis("off")

        plt.tight_layout()
        out_path = os.path.join(save_dir, "training_summary.jpg")
        plt.savefig(out_path, dpi=150)
        print(f"✓ Saved training summary plot to {out_path}")

    except Exception as e:
        print(f"⚠️  Could not generate plots: {e}")
        print("   (This is non-fatal - Ultralytics also saves its own results.jpg"
              "in the run folder automatically.)")

# =========================
# SUMMARY
# =========================

def print_summary(save_dir):
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70 + "\n")

    if save_dir is None:
        print("❌ No save_dir available - training may have failed")
        return

    model_path = os.path.join(save_dir, "weights", "best.pt")

    if os.path.exists(model_path):
        file_size = os.path.getsize(model_path) / 1e6
        print(f"✓ Best model saved: {model_path}")
        print(f"  Model size: {file_size:.1f} MB")
        print(f"\n  Next steps:")
        print(f"  1. Run inference: python eeg_pipeline_5_inference.py")
        print(f"  2. Test on real data: python eeg_pipeline_6_real_inference.py")
    else:
        print(f"❌ Model file not found at {model_path}")

# =========================
# MAIN
# =========================

def main():
    print("\n" + "="*70)
    print("EEG EVENT DETECTION - PART 4: YOLO TRAINING")
    print("="*70)
    print(f"  experiment : {EXPERIMENT}")
    print(f"  model      : {MODEL_SIZE}")
    print(f"  data       : {DATASET_CONFIG}")
    print(f"  imgsz      : {IMAGE_SIZE}")
    print(f"  batch      : {BATCH_SIZE}")
    print(f"  epochs     : {TRAINING_EPOCHS} (patience {PATIENCE})")
    print(f"  cls weight : {CLS_WEIGHT}")
    print(f"  box weight : {BOX_WEIGHT}")
    print(f"  aug preset : {_exp['aug']}  -> translate={AUGMENTATION_PARAMS['translate']} "
          f"scale={AUGMENTATION_PARAMS['scale']} mosaic={AUGMENTATION_PARAMS['mosaic']}")
    print(f"  run name   : train_{MODEL_SIZE}_{EXPERIMENT}")
    if EXPERIMENT.startswith("patient_cv"):
        print("  split      : PATIENT-WISE (no recording spans splits)")
        print("  NOTE       : not comparable to the window-level runs below;")
        print("               expect lower numbers. Aggregate with aggregate_cv.py.")
    else:
        print(f"  BEAT       : val mAP50 0.392 / test mAP50 0.339")
    print("="*70)

    save_dir = train_model()          # capture the real path
    evaluate_model(save_dir)          # pass it through, don't re-guess
    plot_training_results(save_dir)
    print_summary(save_dir)

    print("\n✅ Training Complete!\n")


if __name__ == "__main__":
    main()
