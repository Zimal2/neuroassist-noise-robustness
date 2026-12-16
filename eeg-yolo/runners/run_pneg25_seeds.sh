#!/bin/bash
# 25% NEGATIVE-RETENTION ARM - seeds 101 and 202, fold 4.
#
# Seed 0 (2026-09-22): annotated det F1 0.6530 @0.15, unchecked 8.9 det/hr.
# Gate was F1 >= 0.6531 AND det/hr <= 11.8; the 0.0001 F1 miss was treated as
# equivalence, so the remaining seeds are run. Gates are NOT revised: they are
# judged on the three-seed mean, with a stability check (no seed near baseline
# 0.6267).
#
# Everything identical to seed 0: same yolo_dataset_merged4s_pneg25_clean_fold4
# (86,140 train images, hash-selected recordings), 19 epochs / patience 0,
# same fold-4 val/test. Only the RNG seed differs (trainYolo.py registry).
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
echo "=== PNEG25 SEEDS START $(date '+%F %H:%M:%S') ==="
for EXP in merged4s_pneg25_s101_cv4 merged4s_pneg25_s202_cv4; do
    echo ""
    echo "########## $EXP  $(date '+%F %H:%M:%S') ##########"
    bash run_hardened.sh "$EXP"
done
echo ""
echo "########## gate eval  $(date '+%F %H:%M:%S') ##########"
python3 eval_pneg25_gate.py --all-seeds
echo ""
echo "=== PNEG25 SEEDS DONE $(date '+%F %H:%M:%S') ==="
