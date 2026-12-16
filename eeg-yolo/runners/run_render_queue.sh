#!/bin/bash
# RENDER-EXPERIMENT QUEUE (2026-09-24, replaces run_v2_seeds.sh + run_bipolar_queue.sh
# after the machine hard-froze at ~12:45 with a training run and the bipolar render
# going at once - PROJECT_NOTES SS 6.2h RAM fault).
#
# Two rules learned from that crash:
#   * ONE heavy job at a time. Never render and train concurrently.
#   * RESTARTABLE. Every step is skipped if its output already exists, so after a
#     crash/reboot, relaunching this script picks up where it stopped:
#       systemd-run --user --unit=render-queue --collect \
#         --working-directory="$PWD" bash -c 'bash run_render_queue.sh >> run_render_queue.log 2>&1'
#     A training run interrupted mid-way resumes from its last.pt via run_hardened.sh
#     (the project's standard crash pattern, HANDOFF.md).
#
# Steps: bipolar render -> corpus verification (STOPS on mismatch) -> fold 4 prep
#        -> v2 seeds 101/202 -> score v2 -> bipolar seeds 0/101/202 -> score bipolar
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
say() { echo "[$(date '+%F %H:%M:%S')] $*"; }
say "=== render queue start ==="

# 1. bipolar render (all-or-nothing: the annotation json is written only at the end)
if [ -f eeg_data/merged_annotations4s_bipolar.json ] && grep -q "BUILD COMPLETE" render_bipolar.log 2>/dev/null; then
    say "render: already complete - skip"
else
    say "render: (re)building from scratch"
    rm -rf eeg_images_merged4s_bipolar yolo_labels_merged4s_bipolar
    python3 -u build_merged_dataset.py --bipolar --workers 8 > render_bipolar.log 2>&1
    grep -q "BUILD COMPLETE" render_bipolar.log || { say "render FAILED - STOP"; exit 1; }
    grep -A3 "BUILD COMPLETE" render_bipolar.log
fi

# 2. corpus verification - cheap, always re-run
python3 make_bipolar_clean.py || { say "corpus verification FAILED - STOP"; exit 1; }

# 3. fold 4
if [ -f yolo_dataset_merged4s_bipolar_clean_fold4/data.yaml ] && grep -q "FOLD 4" prep_bipolar_fold4.log 2>/dev/null; then
    say "fold 4: already prepared - skip"
else
    python3 prep_merged_fold.py --fold 4 --clean --bipolar > prep_bipolar_fold4.log 2>&1 \
        || { say "prep FAILED - STOP"; cat prep_bipolar_fold4.log; exit 1; }
    grep -E "images |MISSING" prep_bipolar_fold4.log
fi

train() {
    if [ -f "$1_results.json" ]; then say "$1: done - skip"; return; fi
    say "########## $1 ##########"
    bash run_hardened.sh "$1"
    [ -f "$1_results.json" ] || say "WARNING: $1 left no results json"
}

# 4-5. v2 seeds, then score
train merged4s_v2_s101_cv4
train merged4s_v2_s202_cv4
[ -f eval_render_v2.log ] || { say "scoring v2"; python3 -u eval_render_seeds.py --arm v2; }

# 6-7. bipolar seeds, then score
train merged4s_bip_cv4
train merged4s_bip_s101_cv4
train merged4s_bip_s202_cv4
[ -f eval_render_bipolar.log ] || { say "scoring bipolar"; python3 -u eval_render_seeds.py --arm bipolar; }
say "=== render queue DONE ==="
