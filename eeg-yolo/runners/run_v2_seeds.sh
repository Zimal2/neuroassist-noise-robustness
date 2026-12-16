#!/bin/bash
# V2 RENDER (joint amplitude scaling, A1/A2 dropped) - seeds 101 and 202, fold 4.
# v2 seed 0 gave +0.016 mAP50 over v1 but was retracted in SS 6.2j as a single
# run inside seed noise. Bar (SS 6.2j): +0.025 mAP50 / +0.020 detection F1 on
# 3 seeds vs the v1 3-seed baseline. Only the RNG seed differs from v2 seed 0.
# Launched via systemd-run --user so it lives outside the VS Code cgroup.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
echo "=== V2 SEEDS START $(date '+%F %H:%M:%S') ==="
for EXP in merged4s_v2_s101_cv4 merged4s_v2_s202_cv4; do
    echo ""
    echo "########## $EXP  $(date '+%F %H:%M:%S') ##########"
    bash run_hardened.sh "$EXP"
done
echo ""
echo "=== V2 SEEDS DONE $(date '+%F %H:%M:%S') ==="
