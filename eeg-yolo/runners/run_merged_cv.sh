#!/bin/bash
# Recording-wise 5-fold cross-validation on the MERGED corpus
# (NMT_events + NMT-4K, deduplicated).
#
#   corpus       5,430 recordings, 1,189 annotated, 91,321 original windows
#   augmentation class-aware, retuned for this corpus (Sharp Wave x6 -> x2)
#   split        by RECORDING; augmented copies are train-only
#   training     12 epochs, patience 4, batch 32, workers 12, imgsz 640
#
# Roughly 8 h per fold, ~40 h total. Each fold writes its own log and run
# folder, so a crash in one fold does not lose the folds already finished.
#
# Afterwards:  python3 aggregate_merged_cv.py
#
# CLEAN=1 runs the same five folds on the corpus with the 244 clipped mh_*
# recordings removed (filter_clipped_recordings.py). Build the indices first:
#
#   python3 filter_clipped_recordings.py
#   python3 build_merged_folds.py --clean --inherit
#   CLEAN=1 ./run_merged_cv.sh
#
# --inherit matters: it keeps every surviving recording in the fold it already
# had, so merged_clean_cv* vs merged_cv* differs ONLY by the dropped data and
# not by a reshuffled split.
set -u
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"

mkdir -p train_logs

CLEAN="${CLEAN:-0}"
if [ "$CLEAN" = "1" ]; then
    DS_TAG="_clean"; PREP_FLAG="--clean"; EXP_TAG="clean_"
else
    DS_TAG="";       PREP_FLAG="";        EXP_TAG=""
fi

for K in 0 1 2 3 4; do
    DS="yolo_dataset_merged${DS_TAG}_fold${K}"
    EXP="merged_${EXP_TAG}cv${K}"
    echo "=================================================================="
    echo "FOLD $K  -  building dataset $DS  $(date)"
    echo "=================================================================="
    if [ ! -f "${DS}/data.yaml" ]; then
        python3 prep_merged_fold.py --fold "$K" $PREP_FLAG 2>&1 \
            | tee "train_logs/merged${DS_TAG}_prep_fold${K}.log"
    else
        echo "${DS} already built, reusing"
    fi

    if [ ! -f "${DS}/data.yaml" ]; then
        echo "FOLD $K: dataset build FAILED, skipping training"
        continue
    fi

    echo "=================================================================="
    echo "FOLD $K  -  training $EXP  $(date)"
    echo "=================================================================="
    python3 -u trainYolo.py "$EXP" 2>&1 \
        | tee "train_logs/${EXP}.log"
    echo "FOLD $K DONE  $(date)"
    # The fold dataset is KEPT. aggregate_merged_cv.py needs each fold's test
    # split to score it, and the five together are only ~4.5 GB (the images are
    # symlinks into eeg_images_merged/; just the label copies are real).
done

echo "=================================================================="
echo "ALL FOLDS COMPLETE $(date)"
echo "Now run:  python3 aggregate_merged_cv.py"
echo "=================================================================="
