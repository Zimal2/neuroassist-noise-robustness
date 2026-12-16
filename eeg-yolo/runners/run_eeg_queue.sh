#!/bin/bash
# EEG EXPERIMENT QUEUE - self-restarting wrapper            (2026-09-24)
# =====================================================================
# Same steps as run_render_queue.sh, but this is the copy the BOOT UNIT runs,
# so it is never edited while it is executing (editing a running bash script
# shifts its read offset and makes it execute garbage - that happened once and
# was caught by comparing /proc/<pid>/fdinfo/255 against the old file).
#
# Runs itself, with no Claude and no terminal session involved:
#   * eeg-queue.service   - a permanent --user unit, enabled, linger ON, so it
#                           starts at every boot and survives logout
#   * eeg-queue.timer     - fires every 15 min, so a queue killed by a crash is
#                           picked back up without anyone noticing
#   * three guards        - flock, plus a check for any training or legacy queue
#                           already running, so it can never double-train (two
#                           heavy jobs at once froze this machine on 2026-09-24)
#   * every step skipped if its output exists; interrupted trainings resume
#     from last.pt via run_hardened.sh
#
# Watch:    tail -f run_render_queue.log      Stop: systemctl --user stop eeg-queue.timer
# Status:   systemctl --user status eeg-queue
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
say() { echo "[$(date '+%F %H:%M:%S')] $*"; }

# Core dumps OFF. A dataloader worker segfaulted on 2026-09-24 22:46 (the SS 6.2h
# RAM fault) and apport spent a CPU writing a 2.5 GB core of the 10 GB process
# while training hung. The dump is worthless here; the crash is hardware.
ulimit -c 0

exec 9>/tmp/eeg_render_queue.lock
flock -n 9 || exit 0

# HANG WATCHDOG. run_hardened.sh only reacts when python EXITS. When a worker
# segfaults the main process instead blocks in futex forever, and the log stops
# growing - that hung for 7 min on 2026-09-24 before it was spotted by hand.
# The timer calls this every 15 min, so: if a training is up but its log has not
# grown in 20 min, kill the python. The supervisor then sees a non-zero exit and
# resumes from last.pt, which is its normal crash path.
if pgrep -f "train_hardened.py" >/dev/null; then
    for L in $(ls -t train_logs_*.log 2>/dev/null | head -3); do
        case "$L" in *CRASHED*|*KILLED*) continue;; esac
        AGE=$(( $(date +%s) - $(stat -c %Y "$L") ))
        if [ "$AGE" -gt 1200 ]; then
            say "WATCHDOG: $L stale ${AGE}s while training runs - killing python so the supervisor resumes"
            pkill -9 -f "train_hardened.py --exp"
        fi
        break
    done
fi

if pgrep -f "train_hardened.py" >/dev/null || pgrep -f "run_render_queue.sh" >/dev/null; then
    exit 0                      # a training or the legacy queue is already up
fi
if [ -f eval_render_imgsz960.log ]; then
    exit 0                      # all work done; nothing to do on future boots
fi
source env.sh >/dev/null
say "=== eeg queue start (pid $$) ==="

if [ -f eeg_data/merged_annotations4s_bipolar.json ] && grep -q "BUILD COMPLETE" render_bipolar.log 2>/dev/null; then
    say "render: already complete - skip"
else
    say "render: (re)building from scratch"
    rm -rf eeg_images_merged4s_bipolar yolo_labels_merged4s_bipolar
    python3 -u build_merged_dataset.py --bipolar --workers 8 > render_bipolar.log 2>&1
    grep -q "BUILD COMPLETE" render_bipolar.log || { say "render FAILED - STOP"; exit 1; }
fi

python3 make_bipolar_clean.py || { say "corpus verification FAILED - STOP"; exit 1; }

if [ -f yolo_dataset_merged4s_bipolar_clean_fold4/data.yaml ] && grep -q "FOLD 4" prep_bipolar_fold4.log 2>/dev/null; then
    say "fold 4: already prepared - skip"
else
    python3 prep_merged_fold.py --fold 4 --clean --bipolar > prep_bipolar_fold4.log 2>&1 \
        || { say "prep FAILED - STOP"; cat prep_bipolar_fold4.log; exit 1; }
fi

train() {
    if [ -f "$1_results.json" ]; then say "$1: done - skip"; return; fi
    say "########## $1 ##########"
    bash run_hardened.sh "$1"
    [ -f "$1_results.json" ] || say "WARNING: $1 left no results json"
}

train merged4s_v2_s101_cv4
train merged4s_v2_s202_cv4
[ -f eval_render_v2.log ] || { say "scoring v2"; python3 -u eval_render_seeds.py --arm v2; }

train merged4s_bip_cv4
train merged4s_bip_s101_cv4
train merged4s_bip_s202_cv4
[ -f eval_render_bipolar.log ] || { say "scoring bipolar"; python3 -u eval_render_seeds.py --arm bipolar; }

# imgsz 960 - last, because SS 0 predicts it fails and it is the slowest arm
# (~2.25x the pixels). Safe to stop here: delete nothing, just
# `systemctl --user stop eeg-queue.timer` and it never starts.
train merged4s_960_cv4
train merged4s_960_s101_cv4
train merged4s_960_s202_cv4
[ -f eval_render_imgsz960.log ] || { say "scoring imgsz960"; python3 -u eval_render_seeds.py --arm imgsz960; }
say "=== eeg queue DONE ==="
