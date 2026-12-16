#!/bin/bash
# =============================================================================
#  NO-NEG ON FOLDS 0-3  -  fault-tolerant queue            (v2, 2026-10-01)
# =============================================================================
#  WHY V2. v1 could be stopped dead by one bad input:
#    * a corrupt JPEG crashed fold 1 five times, then hung it for 11 h and
#      wedged /proc so badly that `ps` blocked machine-wide
#    * one unreadable image aborted a whole 46k-image scoring run
#    * when a fold failed, the WHOLE queue exited, so later folds never ran
#  v2 routes around all three. Nothing here stops the queue except finishing.
#
#  WHAT IT DOES, PER FOLD
#    1. prepare the dataset (skipped if present)
#    2. train through run_hardened.sh (which resumes from last.pt on a crash)
#    3. if it produced nothing, report unreadable images and retry ONCE.
#       NOTE: no pre-flight scan and nothing is ever deleted - on this machine
#       a "corrupt" image is nearly always a RAM-corrupted page cache entry,
#       not a bad file (SS 6.2h, 2026-10-01), and retrying is what fixes it.
#    4. if it still failed: log it, LEAVE IT, and move to the next fold
#    5. score whatever folds succeeded - a missing fold is reported, not fatal
#
#  HOW TO CHECK ON IT
#    bash "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK/check.sh"
#    tail -f run_noneg_folds.log
#    systemctl --user status noneg-folds
#
#  RESULT:  eval_noneg_folds.log   (per-fold and 5-fold mean)
#  RESTART: systemctl --user start noneg-folds     (safe any time; skips done work)
# =============================================================================
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1

exec 9>/tmp/noneg_folds.lock
flock -n 9 || exit 0
ulimit -c 0
[ -f eval_noneg_folds.log ] && exit 0

say() { echo "[$(date '+%F %H:%M:%S')] $*"; }

# ---- HANG WATCHDOG ---------------------------------------------------------
# run_hardened.sh only reacts when python EXITS. A segfaulted dataloader worker
# instead leaves the main process blocked in futex forever. The timer runs this
# script every 15 min, so a training whose log has not grown in 25 min is killed
# and the supervisor resumes it from last.pt.
for L in train_logs_merged4s_noneg_cv*.log; do
    [ -f "$L" ] || continue
    case "$L" in *CRASHED*|*HUNG*|*KILLED*) continue;; esac
    AGE=$(( $(date +%s) - $(stat -c %Y "$L") ))
    if pgrep -f "train_hardened.py --exp merged4s_noneg" >/dev/null && [ "$AGE" -gt 1500 ]; then
        say "WATCHDOG: $L stale ${AGE}s - killing so the supervisor resumes" >> run_noneg_folds.log
        pkill -9 -f "train_hardened.py --exp merged4s_noneg"
        sleep 15
    fi
done

# one heavy job at a time (two at once froze this machine on 2026-09-24)
pgrep -f "train_hardened.py" >/dev/null && exit 0
pgrep -f "build_merged_dataset.py" >/dev/null && exit 0

source env.sh >/dev/null
say "=== no-neg folds 0-3 (v2, fault tolerant) : start (pid $$) ==="

FAILED=""
for F in 0 1 2 3; do
    D="yolo_dataset_merged4s_noneg_clean_fold$F"
    EXP="merged4s_noneg_cv$F"

    if [ -f "${EXP}_results.json" ]; then
        say "fold $F: already trained - skip"
        continue
    fi

    if [ ! -f "$D/data.yaml" ]; then
        say "fold $F: preparing dataset"
        if ! python3 -u prep_fold_noneg.py --fold $F >> prep_noneg_fold$F.log 2>&1; then
            say "fold $F: PREP FAILED - skipping this fold, continuing"
            FAILED="$FAILED $F"; continue
        fi
    fi

    say "########## training $EXP (about 4 h) ##########"
    bash run_hardened.sh "$EXP"

    if [ ! -f "${EXP}_results.json" ]; then
        # Retrying is the real protection on this machine: a failed decode is
        # usually a RAM-corrupted page cache entry (SS 6.2h, 2026-10-01), and
        # the identical file reads fine once the page is evicted. Report what
        # cannot be read, but never delete it.
        say "fold $F: no result after first pass - reporting unreadable images and retrying once"
        timeout 900 python3 -u validate_fold_images.py "$D" --splits val \
            >> validate_noneg_fold$F.log 2>&1
        bash run_hardened.sh "$EXP"
    fi

    if [ -f "${EXP}_results.json" ]; then
        # A run can finish with healthy-looking losses and still be useless:
        # fold 1 resumed from a checkpoint damaged by the RAM fault, trained 25
        # epochs with the best val mAP50 of its group, and had weights 50x too
        # large. It emitted 32 boxes per image at conf 0.15 (F1 0.088).
        if ! python3 check_weights_sane.py "$EXP" >> weights_check.log 2>&1; then
            say "fold $F: WEIGHTS DIVERGED - discarding and retraining from scratch"
            mv "../eeg_yolo_runs/train_yolov8s_$EXP" \
               "../eeg_yolo_runs/train_yolov8s_${EXP}_DIVERGED_$(date +%H%M)" 2>/dev/null
            mv "${EXP}_results.json" "${EXP}_results.DIVERGED.json" 2>/dev/null
            bash run_hardened.sh "$EXP"
            python3 check_weights_sane.py "$EXP" >> weights_check.log 2>&1 \
                || say "fold $F: STILL DIVERGED after a clean retrain - leaving it"
        fi
        say "fold $F: trained OK"
    else
        say "fold $F: FAILED TWICE - leaving it and moving on (see train_logs_$EXP.log)"
        FAILED="$FAILED $F"
    fi
done

[ -n "$FAILED" ] && say "folds that did not train:$FAILED  (the scorer will report them as missing)"

say "scoring every fold that has weights"
python3 -u eval_noneg_folds.py
say "=== DONE - read eval_noneg_folds.log ==="
