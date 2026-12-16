#!/bin/bash
# Re-run of seed 202 after systemd-oomd killed the VS Code scope (and with it
# run_pneg25_seeds.sh) on 2026-09-23 08:36, 2 epochs into s202. Started FRESH,
# not resumed, so s202 matches seeds 0 and 101 exactly. The partial run is
# kept as train_yolov8s_merged4s_pneg25_s202_cv4_KILLED_oom_0836.
# Launched via systemd-run --user so it lives in its own cgroup, outside VS Code.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
echo "=== PNEG25 s202 RE-RUN START $(date '+%F %H:%M:%S') ==="
bash run_hardened.sh merged4s_pneg25_s202_cv4
echo ""
echo "########## gate eval  $(date '+%F %H:%M:%S') ##########"
python3 eval_pneg25_gate.py --all-seeds
echo ""
echo "=== PNEG25 SEEDS DONE $(date '+%F %H:%M:%S') ==="
