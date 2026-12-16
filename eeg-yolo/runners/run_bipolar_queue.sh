#!/bin/bash
# BIPOLAR QUEUE (2026-09-24). Unattended chain, each step gated on the last:
#   1. wait for the bipolar render (systemd unit bipolar-render) to finish
#   2. make_bipolar_clean.py - STOPS the queue unless the corpus matches v1 in
#      stubs, classes and time, i.e. unless the montage is the only variable
#   3. prep_merged_fold.py --fold 4 --clean --bipolar
#   4. wait for the v2 seed runs (unit v2-seeds) to free the GPU, score them
#   5. train merged4s_bip seeds 0 / 101 / 202 through run_hardened.sh
#   6. score bipolar against the 3-seed baseline
# Runs as systemd user unit bipolar-queue, outside the VS Code cgroup.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
source env.sh >/dev/null
say() { echo "[$(date '+%F %H:%M:%S')] $*"; }

say "waiting for bipolar-render"
while systemctl --user is-active --quiet bipolar-render; do sleep 120; done
if ! grep -q "BUILD COMPLETE" render_bipolar.log; then
    say "render did not complete - STOP"; exit 1
fi
grep -A3 "BUILD COMPLETE" render_bipolar.log

say "verifying corpus"
python3 make_bipolar_clean.py || { say "corpus verification FAILED - STOP"; exit 1; }

say "preparing fold 4"
python3 prep_merged_fold.py --fold 4 --clean --bipolar || { say "prep FAILED - STOP"; exit 1; }

say "waiting for v2-seeds to finish"
while systemctl --user is-active --quiet v2-seeds; do sleep 300; done
say "scoring v2 seeds"
python3 -u eval_render_seeds.py --arm v2

for EXP in merged4s_bip_cv4 merged4s_bip_s101_cv4 merged4s_bip_s202_cv4; do
    say "########## $EXP ##########"
    bash run_hardened.sh "$EXP"
done

say "scoring bipolar seeds"
python3 -u eval_render_seeds.py --arm bipolar
say "=== BIPOLAR QUEUE DONE ==="
