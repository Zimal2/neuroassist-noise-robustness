#!/bin/bash
# Localisation-targeted experiments, both on the v6 (clean render) dataset.
# Run back to back on the single GPU.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
for EXP in render_800 boxloss_640; do
    echo "=================================================================="
    echo "START $EXP  $(date)"
    echo "=================================================================="
    python trainYolo.py "$EXP" 2>&1 | tee "train_logs/${EXP}.log"
    echo "DONE $EXP  $(date)"
done
echo "ALL EXPERIMENTS COMPLETE $(date)"
