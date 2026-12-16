#!/usr/bin/env bash
# OVERNIGHT RUNNER - stages C then A2, unattended.
#
#   C  : alternative evaluation framings on all 5 finished folds. No training,
#        no disk cost. This is the stage that answers "do we already have
#        60-70% under a defensible metric".
#   A2 : the class-grouping ablation - relabel the SAME 4 s images with the 5
#        fine classes, prep fold 4, train it. Isolates how much of the 3.2x
#        came from collapsing 17 classes into 3.
#
# DELIBERATELY NOT INCLUDED (they need a decision I should not make while you
# are asleep):
#   B1 class-aware augmentation - would add ~200k images (~25 GB) to a disk
#      with ~33 GB free, and the generator is still keyed to 10 s stubs.
#   B2 per-recording amplitude normalisation - needs a full 31 GB re-render.
#   A1 window-length ablation - needs the 26 GB 10 s corpus rebuilt.
#   A3 pre-fix annotation ablation - needs A1's corpus.
# Each of those wants disk freed or an existing corpus deleted first.
#
# Every stage is independent: a failure is logged and the script moves on, so
# one broken stage cannot cost you the whole night.
#
# Usage:  ./run_overnight.sh          (already detached; safe to close the terminal)

cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
export PYTHONPATH="$PWD"
export QT_QPA_PLATFORM=offscreen     # the Qt abort that killed folds 2 and 3
export MPLBACKEND=Agg

LOG=overnight_master.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "=========================================================="
say "OVERNIGHT RUN START   free disk: $(df -h . | awk 'NR==2{print $4}')"
say "=========================================================="

# ---------------------------------------------------------------- STAGE C
say "STAGE C: alternative evaluation framings, all 5 folds"
if python3 -u alt_metrics_4s.py > overnight_C_altmetrics.log 2>&1; then
    say "STAGE C OK -> alt_metrics_4s_results.json"
    tail -28 overnight_C_altmetrics.log | tee -a "$LOG"
else
    say "STAGE C FAILED (see overnight_C_altmetrics.log) - continuing"
fi

# --------------------------------------------------------------- STAGE A2
say "STAGE A2a: relabel the 4 s corpus with the 5 fine classes"
if python3 -u relabel_4s_5class.py > overnight_A2_relabel.log 2>&1; then
    say "STAGE A2a OK"
    tail -12 overnight_A2_relabel.log | tee -a "$LOG"
else
    say "STAGE A2a FAILED - skipping the rest of A2"
    say "RUN COMPLETE (partial)"
    exit 0
fi

say "STAGE A2b: prep fold 4 with the 5-class labels"
if python3 -u prep_merged_fold.py --fold 4 --clean --four-sec-5c \
        > overnight_A2_prep.log 2>&1; then
    say "STAGE A2b OK"
    grep -E "recordings   |>1 split|TOTAL" overnight_A2_prep.log | tee -a "$LOG"
else
    say "STAGE A2b FAILED - skipping training"
    say "RUN COMPLETE (partial)"
    exit 0
fi

say "STAGE A2c: train fold 4, 5-class (~10 h)"
if python3 -u trainYolo.py merged4s5c_cv4 > train_logs_merged4s5c_cv4.log 2>&1; then
    say "STAGE A2c OK"
else
    say "STAGE A2c exited non-zero (may be the harmless Qt abort AFTER eval)"
fi
say "5-class fold 4 test row:"
tr '\r' '\n' < train_logs_merged4s5c_cv4.log \
    | grep -E "^ +(all|Delta|Polyspike|Sharp|Spike) +[0-9]" | tail -6 | tee -a "$LOG"

say "=========================================================="
say "RUN COMPLETE   free disk: $(df -h . | awk 'NR==2{print $4}')"
say "3-class fold 4 was: mAP50 0.408 / mAP50-95 0.273 - compare above"
say "=========================================================="
