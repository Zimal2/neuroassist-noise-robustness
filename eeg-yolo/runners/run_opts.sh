#!/bin/bash
# Optimisations 2 and 3 (1 is done: per-class thresholds gave +0.0001).
#   opt2: multi-scale TTA without the flip, fold 4, no retraining   (~40 min)
#   opt3: multi-seed ensemble - two extra seeds on fold 4           (~6 h)
# Hardened for this machine: core 7 excluded (see PROJECT_NOTES 6.2h), each
# training retried up to 3x on an early crash, partial runs preserved.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
PY=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python
CPUS="0-6,8-14"
run() { QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg taskset -c "$CPUS" $PY -u "$@"; }

echo "=== OPT2: multi-scale TTA (no flip)  $(date +%H:%M) ==="
run opt2_scale_tta.py > opt2_scale_tta.log 2>&1
[ $? -eq 0 ] && grep -aE "BEST single|delta|^  0\." opt2_scale_tta.log | tail -8 \
             || { echo "!! opt2 failed"; tail -5 opt2_scale_tta.log; }

for EXP in merged4s_s101_cv4 merged4s_s202_cv4; do
    for ATTEMPT in 1 2 3; do
        echo ""
        echo "=== OPT3 [$EXP] attempt $ATTEMPT  $(date +%H:%M) ==="
        rm -rf /home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8*_${EXP}
        run trainYolo.py "$EXP" > "train_logs_${EXP}.log" 2>&1
        RC=$?
        EPOCHS=$(tr '\r' '\n' < "train_logs_${EXP}.log" | grep -acE "^ +all +[0-9]")
        if [ "$RC" -eq 0 ]; then
            echo "--- $EXP OK ($EPOCHS eval rows). TEST:"
            tr '\r' '\n' < "train_logs_${EXP}.log" \
              | awk '/Testing on test set/{f=1} f && /^ +all +[0-9]/{print; exit}'
            break
        fi
        echo "!! $EXP rc=$RC with $EPOCHS eval rows"
        if [ "$EPOCHS" -gt 2 ]; then
            echo "   (real progress - keeping, not retrying)"; break
        fi
        sleep 20
    done
done

echo ""
echo "=== fusing the seed ensemble  $(date +%H:%M) ==="
run opt3_seed_ensemble.py > opt3_seed_ensemble.log 2>&1
[ $? -eq 0 ] && tail -14 opt3_seed_ensemble.log || { echo "!! fusion failed"; tail -5 opt3_seed_ensemble.log; }
echo ""
echo "=== ALL OPTS DONE $(date +%H:%M) ==="
echo "baseline fold4: detection F1 0.616 @ conf 0.15 | class-aware 0.537 | mAP50 0.4079"
