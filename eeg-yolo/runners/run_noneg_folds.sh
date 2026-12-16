#!/bin/bash
# =============================================================================
#  NO-NEG ON FOLDS 0-3  -  does the fold-4 gain generalise?
# =============================================================================
#
#  WHAT THIS DOES
#    Fold 4 showed +0.036 detection F1 for dropping the 4,267 never-read
#    recordings from training. One fold proves nothing, so this trains the same
#    arm on folds 0, 1, 2 and 3 and scores all five together.
#
#  WHY IT DOES NOT WAIT FOR THE NEUROLOGIST
#    It measures accuracy on recordings a doctor DID annotate, where a false
#    positive really is one. The reader question - are the extra flags on
#    NEVER-READ recordings real? - is separate, and decides which arm to ship,
#    not whether this gain exists.
#
#  HOW TO CHECK ON IT   (any terminal, any folder, any time)
#    bash "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK/check.sh"
#        ^ plain-English dashboard: what is running, how far along, what is left
#    tail -f "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK/run_noneg_folds.log"
#        ^ this queue's own log, one line per step
#    systemctl --user status noneg-folds
#        ^ is the service alive
#
#  THE RESULT, WHEN IT IS DONE
#    eval_noneg_folds.log        <- read this one. Per-fold and 5-fold mean.
#    eval_noneg_folds_results.json
#
#  IT SURVIVES EVERYTHING
#    Runs as the systemd user service `noneg-folds`, with linger on, so closing
#    VS Code, closing the terminal, logging out, or losing Claude changes
#    nothing. A timer restarts it if the machine crashes or reboots. Every step
#    is skipped if its output already exists, so restarting is always safe:
#        systemctl --user start noneg-folds
#
#  TO STOP IT
#    systemctl --user stop noneg-folds.timer && systemctl --user stop noneg-folds
#
#  EARLY-STOP RULE
#    After fold 0 it compares against that fold's baseline. If no-neg is not
#    ahead, the queue stops there rather than spending 12 more hours - the
#    fold-4 gain would not be generalising. This is a STOPPING rule only;
#    one fold being ahead proves nothing on its own.
# =============================================================================
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1

exec 9>/tmp/noneg_folds.lock
flock -n 9 || exit 0                       # never two copies
ulimit -c 0                                # no 2 GB core dumps (SS 6.2h)
[ -f eval_noneg_folds.log ] && exit 0      # all done already
# HANG WATCHDOG. run_hardened.sh only reacts when python EXITS. When a
# dataloader worker segfaults (the SS 6.2h RAM fault) the main process blocks in
# futex instead, forever: on 2026-09-30 fold 1 hung at 20:55 and was still hung
# 11 h later, and the stuck process even made `ps`/`pgrep` block on its /proc
# entry. The timer calls this script every 15 min, so: if a training is up but
# its log has not grown in 25 min, kill it. run_hardened.sh then sees a non-zero
# exit and resumes from last.pt, which is its normal crash path.
for L in train_logs_merged4s_noneg_cv*.log; do
    [ -f "$L" ] || continue
    case "$L" in *CRASHED*|*KILLED*) continue;; esac
    AGE=$(( $(date +%s) - $(stat -c %Y "$L") ))
    if pgrep -f "train_hardened.py --exp merged4s_noneg" >/dev/null && [ "$AGE" -gt 1500 ]; then
        echo "[$(date '+%F %H:%M:%S')] WATCHDOG: $L stale ${AGE}s while training runs - killing it so the supervisor resumes" >> run_noneg_folds.log
        pkill -9 -f "train_hardened.py --exp merged4s_noneg"
        sleep 15
    fi
done

# never run alongside another heavy job - two at once froze the machine once
if pgrep -f "train_hardened.py" >/dev/null || pgrep -f "build_merged_dataset.py" >/dev/null; then
    exit 0
fi

source env.sh >/dev/null
say() { echo "[$(date '+%F %H:%M:%S')] $*"; }
say "=== no-neg folds 0-3 : start (pid $$) ==="

for F in 0 1 2 3; do
    D="yolo_dataset_merged4s_noneg_clean_fold$F"
    if [ -f "$D/data.yaml" ]; then
        say "fold $F dataset: already prepared - skip"
    else
        say "fold $F: preparing dataset"
        python3 -u prep_fold_noneg.py --fold $F >> prep_noneg_fold$F.log 2>&1 \
            || { say "fold $F prep FAILED - STOP"; tail -5 prep_noneg_fold$F.log; exit 1; }
    fi

    EXP="merged4s_noneg_cv$F"
    if [ -f "${EXP}_results.json" ]; then
        say "$EXP: already trained - skip"
    else
        say "########## training $EXP  (about 4 h) ##########"
        bash run_hardened.sh "$EXP"
    fi

    # early stop: after the FIRST new fold, check the gain is really there
    if [ "$F" = 0 ] && [ ! -f screen_noneg_fold0.log ]; then
        say "scoring fold 0 against its baseline"
        python3 -u eval_noneg_folds.py --fold 0 > screen_noneg_fold0.log 2>&1
        RC=$?
        cat screen_noneg_fold0.log
        if [ "$RC" != 0 ]; then
            say "STOPPED after fold 0 - no-neg is not ahead, so the fold-4 gain"
            say "is not generalising. Folds 1-3 skipped. See screen_noneg_fold0.log."
            say "To run them anyway: systemctl --user start noneg-folds"
            exit 0
        fi
    fi
done

say "scoring all 5 folds"
python3 -u eval_noneg_folds.py
say "=== DONE - read eval_noneg_folds.log ==="
