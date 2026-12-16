#!/bin/bash
# =============================================================================
# REBUILD PIPELINE - one stage at a time, each starting as the previous ends.
# Written 2026-11-25 after the move to this host (eeg_data/, the rendered corpus,
# the venv and most weights did not come across; see check_rebuild.py).
#
#   00 deps        finish the venv (waits for any pip already installing into it)
#   01 dups        eeg_data/verified_duplicates.json   (signal-correlation pairs)
#   02 manifest    eeg_data/merged_manifest.json
#   03 render      eeg_images_merged4s/ + yolo_labels_merged4s/   (hours, CPU)
#   04 clipped     drop recordings whose CSV clock overruns the EDF
#   05 folds       eeg_data/merged_folds4s_clean.json   (recording-wise 5-fold)
#   06 prep        yolo_dataset_merged4s_clean_fold{0..4}/
#   07 geometry    verify_time_mapping.py   (every box re-derived from the CSV)
#   08 check       fold counts vs original + re-score the ORIGINAL fold-4 weights
#   09 archive     move the original-host run dirs aside (never deleted)
#   10-14 train    baseline merged4s_cv{4,0,1,2,3}, ~4-6 h each, GPU
#   15 eval        baseline 5-fold annotated detection F1 on the rebuilt corpus
#
# LABELS: built with the frozen pre-2026-09-24 parser (EEG_LABEL_PARSER below),
# the parser every recorded result used, so the new baseline is comparable.
#
# SAFE TO RESTART AT ANY TIME. A finished stage leaves rebuild_state/<stage>.done
# and is skipped. A flock stops two copies. The systemd timer re-runs this every
# 15 min, so a crash or a reboot just resumes. A stage that fails 3 times stops
# the pipeline (rebuild_state/FAILED) instead of looping forever.
#
# WATCHDOG: if a stage shows no progress for its stall limit while still alive,
# it is killed. For training only the python process is killed, so
# run_hardened.sh resumes from last.pt; anything else counts as a failed try.
#
# Check on it:   bash rebuild_status.sh
# Stop it:       systemctl --user disable --now eeg-rebuild.timer eeg-rebuild.service
#                (disable, not just stop - PROJECT_NOTES 6.2h-ter)
# NEVER edit this file while it runs: bash reads scripts by byte offset.
# =============================================================================
set -u
W="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
cd "$W" || exit 1
ROOT="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main"
PY="$ROOT/eegenv/bin/python"
PIP="$ROOT/eegenv/bin/pip"
RUNS="$ROOT/eeg_yolo_runs"
S="$W/rebuild_state"
LOG="$W/run_rebuild_pipeline.log"
mkdir -p "$S" "$W/original_host_results"

export PATH="$ROOT/eegenv/bin:$PATH"
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTHONUNBUFFERED=1
export EEG_LABEL_PARSER=loadWindows_prefix_20260924
export EEG_TRAIN_WORKERS=8   # 12 workers -> oomd kill on fold 0 (2026-11-26 19:13)
TRAIN_ORDER="4 0 1 2 3"          # fold 4 first: the fold with recorded numbers

say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

exec 9>"$S/lock"
flock -n 9 || { echo "[$(date '+%F %H:%M:%S')] another copy is running - exit" >> "$LOG"; exit 0; }

[ -f "$S/FAILED" ] && { say "FAILED marker present ($(cat "$S/FAILED")) - fix it, then: rm '$S/FAILED'"; exit 0; }
[ -f "$S/ALL.done" ] && exit 0

# ---------------------------------------------------------------- watchdog ---
# run_stage NAME STALL_MIN HEARTBEAT KILL_PATTERN -- cmd...
#   HEARTBEAT    shell snippet printing a number that grows while working
#                ("" = size of the stage log)
#   KILL_PATTERN pkill -f pattern to kill on a stall ("" = the whole stage)
run_stage() {
    local name="$1" stall="$2" hb="$3" killpat="$4"; shift 5
    [ -f "$S/$name.done" ] && return 0
    local slog="$W/rebuild_logs/$name.log"; mkdir -p "$W/rebuild_logs"
    local tries; tries=$(cat "$S/$name.tries" 2>/dev/null || echo 0)
    tries=$((tries + 1)); echo "$tries" > "$S/$name.tries"
    say ">>> $name (try $tries)  log: rebuild_logs/$name.log"
    echo "===== $(date '+%F %H:%M:%S') try $tries: $*" >> "$slog"
    setsid "$@" >> "$slog" 2>&1 &
    local pid=$! last="" same=0 v
    while kill -0 "$pid" 2>/dev/null; do
        sleep 60
        if [ -n "$hb" ]; then v=$(eval "$hb" 2>/dev/null); else v=$(stat -c %s "$slog"); fi
        if [ "$v" = "$last" ]; then same=$((same + 1)); else same=0; last="$v"; fi
        if [ "$same" -ge "$stall" ]; then
            say "!! $name: no progress for $stall min - watchdog kill"
            if [ -n "$killpat" ]; then pkill -9 -f "$killpat"; else kill -9 -- "-$pid" 2>/dev/null; fi
            same=0
        fi
    done
    wait "$pid"; local rc=$?
    if [ "$rc" -eq 0 ] && stage_ok "$name"; then
        touch "$S/$name.done"; rm -f "$S/$name.tries"
        say "<<< $name done"
        return 0
    fi
    say "!! $name failed (rc=$rc, try $tries/3) - see rebuild_logs/$name.log"
    if [ "$tries" -ge 3 ]; then
        echo "$name" > "$S/FAILED"; say "!! $name failed 3 times - pipeline STOPPED"
    fi
    exit 1
}

# per-stage success checks beyond rc=0
stage_ok() {
    case "$1" in
        00_deps)     "$PY" -c "import torch, ultralytics, mne, cv2; assert torch.cuda.is_available()" ;;
        01_dups)     [ -s eeg_data/verified_duplicates.json ] ;;
        02_manifest) [ -s eeg_data/merged_manifest.json ] ;;
        03_render)   [ -s eeg_data/merged_build4s_report.json ] && [ -s eeg_data/merged_annotations4s.json ] ;;
        04_clipped)  [ -s eeg_data/merged_annotations4s_clean.json ] ;;
        05_folds)    [ -s eeg_data/merged_folds4s_clean.json ] ;;
        06_prep)     for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_clean_fold$k/data.yaml" ] || return 1; done ;;
        train_cv*)   local k=${1#train_cv}
                     [ -s "merged4s_cv${k}_results.json" ] || return 1
                     if ! "$PY" check_weights_sane.py "merged4s_cv$k" >> "$W/rebuild_logs/$1.log" 2>&1; then
                         say "!! merged4s_cv$k weights DIVERGED - deleting run so it retrains from scratch"
                         mv "$RUNS/train_yolov8s_merged4s_cv$k" "$RUNS/_diverged_$(date +%s)_merged4s_cv$k"
                         mv "merged4s_cv${k}_results.json" "rebuild_logs/merged4s_cv${k}_results.DIVERGED.json"
                         return 1
                     fi ;;
        *)           return 0 ;;
    esac
}

say "================ pipeline start (pid $$) ================"

# 00 - venv. Another pip may already be installing torch into it; never run two.
deps() {
    while pgrep -f "eegenv/bin/pip" > /dev/null; do echo "waiting for running pip..."; sleep 30; done
    "$PIP" install "torch==2.11.0" torchvision --index-url https://download.pytorch.org/whl/cu128 &&
    "$PIP" install "ultralytics==8.4.124" "mne==1.12.1" "numpy==2.5.2" "pandas==3.0.5" \
        "scipy==1.18.0" opencv-python-headless tqdm matplotlib pyyaml scikit-learn &&
    { "$PIP" uninstall -y opencv-python || true; } &&
    # opencv-python and -headless share one cv2/ dir: the uninstall above deletes
    # it for both, so the headless wheel must be force-reinstalled afterwards.
    "$PIP" install --force-reinstall --no-deps opencv-python-headless==5.1.0.95 &&
    "$PY" -c "import torch, ultralytics, mne, cv2, numpy; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, mne.__version__, cv2.__version__, numpy.__version__)"
}
export -f deps; export PY PIP
run_stage 00_deps 60 "du -s $ROOT/eegenv | cut -f1" "" -- bash -c deps

run_stage 01_dups     30 "" "" -- "$PY" -u make_verified_duplicates.py
run_stage 02_manifest 45 "" "" -- "$PY" -u build_merged_manifest.py

# 03 - the long CPU job. Heartbeat = images written. Needs ~35 GB.
FREE_GB=$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)
if [ ! -f "$S/03_render.done" ] && [ "$FREE_GB" -lt 50 ]; then
    say "!! only ${FREE_GB} GB free, render needs ~35 GB + headroom - stopping"; echo "03_render (disk)" > "$S/FAILED"; exit 1
fi
run_stage 03_render 20 "find eeg_images_merged4s -name '*.jpg' 2>/dev/null | wc -l" "build_merged_dataset.py" \
    -- "$PY" -u build_merged_dataset.py --workers 12

run_stage 04_clipped 30 "" "" -- "$PY" -u filter_clipped_recordings.py
run_stage 05_folds   30 "" "" -- "$PY" -u build_merged_folds.py --four-sec --clean
prep() { for k in 0 1 2 3 4; do "$PY" -u prep_merged_fold.py --fold "$k" --four-sec --clean || return 1; done; }
export -f prep
run_stage 06_prep    30 "" "" -- bash -c prep
run_stage 07_geometry 60 "" "" -- "$PY" -u verify_time_mapping.py

# 08 - compare with the original host. Re-scores the two surviving ORIGINAL
# fold-4 weights (recorded: baseline 0.6362, no-neg 0.6610). Its outputs are
# renamed so they never overwrite the historical logs or pollute later caches.
# 2026-11-26: the re-score of the ORIGINAL fold-4 weights was removed. The
# corrected NMT-4K release changes the fold split, so those weights trained on
# some of the new test recordings and their score is meaningless (they are
# archived in eeg_yolo_runs/_original_host/). Only the count comparison remains.
check() {
    "$PY" -u check_rebuild.py
}
export -f check
run_stage 08_check 30 "" "" -- bash -c check

# 09 - move the original-host run dirs aside so retraining starts clean.
archive() {
    mkdir -p "$RUNS/_original_host"
    for k in 0 1 2 3 4; do
        d="$RUNS/train_yolov8s_merged4s_cv$k"
        [ -d "$d" ] && [ ! -e "$RUNS/_original_host/$(basename "$d")" ] && mv "$d" "$RUNS/_original_host/"
        for f in "merged4s_cv${k}_results.json" "train_logs_merged4s_cv$k.log"; do
            [ -f "$f" ] && mv "$f" original_host_results/
        done
    done
    ls "$RUNS/_original_host"
}
export -f archive; export RUNS
run_stage 09_archive 10 "" "" -- bash -c archive

# 10-14 - baseline retrain, one fold at a time. run_hardened.sh resumes on crash.
for k in $TRAIN_ORDER; do
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
    run_stage "train_cv$k" 25 "stat -c %s train_logs_merged4s_cv$k.log" "train_hardened.py --exp merged4s_cv$k --stage" \
        -- bash run_hardened.sh "merged4s_cv$k"
done

run_stage 15_eval 30 "" "" -- "$PY" -u eval_baseline_folds.py

touch "$S/ALL.done"
say "================ ALL STAGES DONE ================"
say "results: check_rebuild_results.json, rebuild_logs/08_check.log, eval_baseline_folds.log"
