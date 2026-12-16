#!/bin/bash
# v3 pipeline: wait for the render, then clean-annotate, prep fold 4, train.
# v3 = A1/A2 dropped ONLY (per-channel scaling kept), de-confounding --v2.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
PY=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python

# Wait on the RENDER PID, not a pgrep pattern: this script's own command line
# contains the pattern, so pgrep -f would match itself and wait forever
# (PROJECT_NOTES 10.5). Also detect a stall - the first v3 render deadlocked at
# 99.9% with every worker in futex_do_wait and sat there for 6 hours.
RPID="$1"
echo "[1/4] waiting for render pid $RPID"
LAST=0; STALL=0
while kill -0 "$RPID" 2>/dev/null; do
    sleep 60
    N=$(ls eeg_images_merged4s_v3 2>/dev/null | wc -l)
    if [ "$N" -eq "$LAST" ]; then
        STALL=$((STALL+1))
        if [ "$STALL" -ge 12 ]; then
            echo "STALLED: image count stuck at $N for 12 min - killing render"
            kill -9 "$RPID" 2>/dev/null
            exit 1
        fi
    else
        STALL=0
    fi
    LAST=$N
done
grep -q "BUILD COMPLETE" render_v3.log || { echo "RENDER FAILED"; tail -5 render_v3.log; exit 1; }
grep -aE "BUILD COMPLETE|recordings processed|total boxes" render_v3.log

echo "[2/4] applying v1's 271-recording exclusion list (holds corpus composition fixed)"
$PY - <<'PYEOF' || exit 1
import json
v1=json.load(open('eeg_data/merged_annotations4s_clean.json'))
v3=json.load(open('eeg_data/merged_annotations4s_v3.json'))
excl=set(v1['excluded_recordings'])
kept=[w for w in v3['windows'] if w['rec_id'] not in excl]
assert {w['stub'] for w in kept}=={w['stub'] for w in v1['windows']}, "stub set differs from v1!"
out=dict(v3); out['windows']=kept; out['excluded_recordings']=sorted(excl)
json.dump(out,open('eeg_data/merged_annotations4s_v3_clean.json','w'))
print("   %d windows, stub set identical to v1"%len(kept))
PYEOF

echo "[3/4] prepping fold 4"
$PY -u prep_merged_fold.py --fold 4 --clean --v3 2>&1 | tail -12 || exit 1

echo "[4/4] training merged4s_v3_cv4"
rm -rf /home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8s_merged4s_v3_cv4
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg $PY -u trainYolo.py merged4s_v3_cv4 \
    > train_logs_merged4s_v3_cv4.log 2>&1 || { echo "TRAIN FAILED"; exit 1; }

echo "=== V3 DONE ==="
tr '\r' '\n' < train_logs_merged4s_v3_cv4.log | grep -aA1 "Testing on test set" | tail -2
echo "baseline v1 TEST: mAP50 0.4079  mAP50-95 0.2730"
echo "bundled  v2 TEST: mAP50 0.4240  mAP50-95 0.2880"
