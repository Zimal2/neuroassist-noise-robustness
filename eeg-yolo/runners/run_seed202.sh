#!/bin/bash
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
PY=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python
for ATTEMPT in 1 2 3 4; do
    echo "=== merged2s_s202_cv4 attempt $ATTEMPT $(date +%H:%M) ==="
    rm -rf /home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8s_merged2s_s202_cv4
    QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg taskset -c 0-6,8-14 \
        $PY -u trainYolo.py merged2s_s202_cv4 > train_logs_merged2s_s202_cv4.log 2>&1
    RC=$?; E=$(tr '\r' '\n' < train_logs_merged2s_s202_cv4.log | grep -acE "^ +all +[0-9]")
    if [ "$RC" -eq 0 ] && [ "$E" -gt 0 ]; then
        echo "--- OK ($E eval rows). TEST:"
        tr '\r' '\n' < train_logs_merged2s_s202_cv4.log \
          | awk '/Testing on test set/{f=1} f && /^ +all +[0-9]/{print; exit}'
        break
    fi
    echo "!! rc=$RC, $E eval rows - retrying"
    sleep 30
done
echo "=== SEED202 DONE $(date +%H:%M) ==="
