#!/bin/bash
# 2-SECOND WINDOW EXPERIMENT
# Single variable vs the 4 s baseline: WINDOW_SEC only. Same render, channels,
# classes, clean exclusion list and per-recording fold assignment.
# Motivation: Leednet reports 2 s optimal, NeuroAssist uses 2 s; we tested
# 10s->4s but never 4s->2s. Median event is 1.7 s = 43% of a 4 s frame, ~85% of
# a 2 s frame - should help detection, may hurt localisation.
# Bar to clear: +0.025 mAP50 (2 sd of the measured seed noise), on 3 seeds.
# Baseline fold 4: mAP50 0.4079 | detection F1 0.616 @conf 0.15
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
PY=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python
CPUS="0-6,8-14"
# Wait on the LOG, not a PID. Capturing the render's pid by grepping ps has
# gone wrong three times this session: setsid wrappers exit immediately, and a
# grep-based kill matches its own shell. The completion marker plus a stall
# detector needs no pid at all.
echo "[1/4] render already complete - skipping"
LAST=0; STALL=0
while false; do
    sleep 60
    N=$(ls eeg_images_merged2s 2>/dev/null | wc -l)
    if [ "$N" -eq "$LAST" ]; then
        STALL=$((STALL+1))
        if [ "$STALL" -ge 12 ]; then
            echo "STALLED: image count stuck at $N for 12 min"; exit 1
        fi
    else
        STALL=0
    fi
    LAST=$N
done
grep -q "BUILD COMPLETE" render_2s.log || { echo "RENDER FAILED"; tail -5 render_2s.log; exit 1; }
grep -aE "BUILD COMPLETE|recordings processed|windows written|total boxes" render_2s.log

echo "[2/4] applying the same 271-recording exclusion list as the 4 s corpus"
$PY - <<'PYEOF' || exit 1
import json
v1=json.load(open('eeg_data/merged_annotations4s_clean.json'))
s2=json.load(open('eeg_data/merged_annotations2s.json'))
excl=set(v1['excluded_recordings'])
# Also drop any recording the 4 s corpus does not have. Six pure-background
# recordings picked up 2 s windows that the 10% background subsampling had
# dropped at 4 s; they are absent from merged_folds4s_clean.json, so prep
# KeyErrors on them - and keeping them would change the recording set and
# break the single-variable comparison.
folds=set(json.load(open('eeg_data/merged_folds4s_clean.json')))
kept=[w for w in s2['windows'] if w['rec_id'] not in excl and w['rec_id'] in folds]
out=dict(s2); out['windows']=kept; out['excluded_recordings']=sorted(excl)
json.dump(out,open('eeg_data/merged_annotations2s_clean.json','w'))
recs={w['rec_id'] for w in kept}
assert recs <= folds
print("   %d windows, %d recordings (4 s corpus: 232,503 / 5,174)"%(len(kept),len(recs)))
PYEOF

echo "[3/4] prepping fold 4"
$PY -u prep_merged_fold.py --fold 4 --clean --two-sec 2>&1 | tail -12 || exit 1

echo "[4/4] training 3 seeds"
for EXP in merged2s_cv4 merged2s_s101_cv4 merged2s_s202_cv4; do
    for ATTEMPT in 1 2 3; do
        echo ""
        echo "=== [$EXP] attempt $ATTEMPT $(date +%H:%M) ==="
        rm -rf /home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8*_${EXP}
        QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg taskset -c "$CPUS" \
            $PY -u trainYolo.py "$EXP" > "train_logs_${EXP}.log" 2>&1
        RC=$?; EPOCHS=$(tr '\r' '\n' < "train_logs_${EXP}.log" | grep -acE "^ +all +[0-9]")
        if [ "$RC" -eq 0 ] && [ "$EPOCHS" -gt 0 ]; then
            echo "--- $EXP OK ($EPOCHS eval rows). TEST:"
            tr '\r' '\n' < "train_logs_${EXP}.log" \
              | awk '/Testing on test set/{f=1} f && /^ +all +[0-9]/{print; exit}'
            break
        fi
        echo "!! $EXP FAILED: rc=$RC, $EPOCHS eval rows"
        [ "$EPOCHS" -gt 2 ] && { echo "   (real progress - keeping)"; break; }
        sleep 20
    done
done
echo ""
echo "=== 2s EXPERIMENT DONE $(date +%H:%M) ==="
echo "4 s baseline fold4: mAP50 0.4079 (seeds 0.408/0.401/0.384, sd 0.012)"
echo "must clear +0.025 mAP50 to count"
