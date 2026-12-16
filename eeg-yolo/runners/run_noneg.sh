#!/bin/bash
# NEGATIVE-SET ABLATION - three seeds, fold 4.
#
# Tests whether never-read recordings (47.9% of the corpus, 82.9% of all
# background windows) suppress detection by supplying false background.
#
# Each arm: train = annotated recordings only (67,742 images), val and test
# = the UNFILTERED baseline fold-4 splits. 25 epochs / patience 0 is a step
# match to the baseline's 12 epochs on 139,628 images (52,900 vs 52,356).
#
# Compare against the EXISTING fold-4 three-seed baseline, which is already
# measured and is not re-run here:
#     detection F1  0.616 / 0.599 / 0.598   mean 0.604  sd 0.0101
#     mAP50         0.408 / 0.401 / 0.384   mean 0.398  sd 0.0123
# Decision rule from PROJECT_NOTES SS 6.2j: >= ~2 sd, i.e. +0.020 detection
# F1 or +0.025 mAP50, before this counts as a real effect.
#
# Uses run_hardened.sh for every arm: this machine has a confirmed RAM fault.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
echo "=== NEGATIVE-SET ABLATION START $(date '+%F %H:%M:%S') ==="
for EXP in merged4s_noneg_cv4 merged4s_noneg_s101_cv4 merged4s_noneg_s202_cv4; do
    echo ""
    echo "########## $EXP  $(date '+%F %H:%M:%S') ##########"
    bash run_hardened.sh "$EXP"
done
echo ""
echo "=== NEGATIVE-SET ABLATION DONE $(date '+%F %H:%M:%S') ==="
