#!/bin/bash
# Two fold-4 experiments, back to back, hardened against this machine's
# intermittent segfaults.
#
#   1c : single_cls=True on the original dataset - can detection F1 beat 0.598?
#   m  : yolov8m at batch 32 - fair re-test (the old verdict was VRAM-confounded)
#
# HARDENING (see PROJECT_NOTES / session 2026-09-03):
#   * taskset excludes CPUs 7 and 15 (both threads of core 7). ~2/3 of ~30
#     segfaults across unrelated programs landed on that core. Costs ~6% speed.
#   * each experiment is retried up to 3 times: a segfault at startup is cheap
#     to retry, and the fault is intermittent rather than deterministic.
#   * a run that produced epochs but then died is NOT retried blindly - the log
#     is kept so a partial result can be inspected.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
PY=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python
CPUS="0-6,8-14"

for EXP in merged4s_1c_cv4 merged4s_m_cv4; do
    for ATTEMPT in 1 2 3; do
        echo ""
        echo "=== [$EXP] attempt $ATTEMPT  $(date +%H:%M) ==="
        rm -rf /home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8*_${EXP}
        QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg \
            taskset -c "$CPUS" $PY -u trainYolo.py "$EXP" \
            > "train_logs_${EXP}.log" 2>&1
        RC=$?
        EPOCHS=$(tr '\r' '\n' < "train_logs_${EXP}.log" | grep -acE "^ +all +[0-9]")
        if [ "$RC" -eq 0 ]; then
            echo "--- $EXP OK after $EPOCHS eval rows. TEST:"
            tr '\r' '\n' < "train_logs_${EXP}.log" \
              | awk '/Testing on test set/{f=1} f && /^ +all +[0-9]/{print; exit}'
            break
        fi
        echo "!! $EXP exited rc=$RC with $EPOCHS eval rows"
        if [ "$EPOCHS" -gt 2 ]; then
            echo "   (got real training progress - keeping log, not retrying)"
            cp "train_logs_${EXP}.log" "train_logs_${EXP}.partial.log"
            break
        fi
        echo "   (crashed early - retrying)"
        sleep 20
    done
done
echo ""
echo "=== ALL DONE $(date +%H:%M) ==="
echo "baseline v1 fold4 TEST: mAP50 0.4079  mAP50-95 0.2730  | detection F1 0.598"
