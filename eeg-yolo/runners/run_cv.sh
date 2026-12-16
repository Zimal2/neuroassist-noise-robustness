#!/bin/bash
# Patient-wise 5-fold cross-validation on the class-aware v7 dataset.
#
# Builds each fold's dataset then trains on it, one fold at a time on the single
# GPU. Datasets are symlink-based so all five folds together cost ~0 extra disk
# for images (labels are real copies, ~56 MB each).
#
# Total runtime is roughly 17-18 h. Safe to run overnight; each fold writes its
# own log and its own run folder, so a crash in one fold does not lose the ones
# already finished.
#
# Afterwards:  python aggregate_cv.py
set -u
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"

mkdir -p train_logs

for K in 0 1 2 3 4; do
    echo "=================================================================="
    echo "FOLD $K  -  building dataset  $(date)"
    echo "=================================================================="
    python3 datasetPrep.py v7 --fold "$K" 2>&1 | tee "train_logs/cv_prep_fold${K}.log"

    if [ ! -f "yolo_dataset_v7_fold${K}/data.yaml" ]; then
        echo "FOLD $K: dataset build FAILED, skipping training for this fold"
        continue
    fi

    echo "=================================================================="
    echo "FOLD $K  -  training  $(date)"
    echo "=================================================================="
    python3 trainYolo.py "patient_cv${K}" 2>&1 | tee "train_logs/patient_cv${K}.log"
    echo "FOLD $K DONE  $(date)"
done

echo "=================================================================="
echo "ALL FOLDS COMPLETE $(date)"
echo "Now run:  python3 aggregate_cv.py"
echo "=================================================================="
