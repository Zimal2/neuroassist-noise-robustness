#!/bin/bash
# =============================================================================
# SLOWING SPLIT focal/diffuse (4 classes)                       (2026-12-12)
# =============================================================================
#   prep     prep_fold_slowsplit.py folds 0-4 (tuev data, Slowing -> focal/diffuse)
#   train    merged4s_slowsplit_cv0..cv4 (hneg/tuev recipe and epochs)
#   infer    infer_slowsplit.py (predict NMT + TUEV, merge diffuse back into Slowing)
#   eval_f   eval_slowsplit.py --folds -> eval_slowsplit_folds.log
#   eval_x   eval_slowsplit_ext.py     -> eval_slowsplit_ext.log (TUEV eval subset)
# Separate from every existing arm: new dirs, runs, logs, state. Unit: eeg-slowsplit.
# =============================================================================
set -u
W="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
cd "$W" || exit 1
ROOT="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main"
PY="$ROOT/eegenv/bin/python"
RUNS="$ROOT/eeg_yolo_runs"
S="$W/slowsplit_state"
LOG="$W/run_slowsplit.log"
mkdir -p "$S" "$W/slowsplit_logs"
export PATH="$ROOT/eegenv/bin:$PATH"
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTHONUNBUFFERED=1
export EEG_LABEL_PARSER=loadWindows_prefix_20260924
export EEG_TRAIN_WORKERS=2   # 4 looped on oomd 2026-12-02/03 (79 restarts, fold 0 stuck at epoch 6)
export EEG_NONEG_EPOCHS=23

say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

exec 9>"$S/lock"
flock -n 9 || { echo "[$(date '+%F %H:%M:%S')] another copy is running - exit" >> "$LOG"; exit 0; }
pgrep -f "run_followups.sh" > /dev/null && { say "rebuild pipeline still running - exit"; exit 0; }

# run_stage NAME STALL_MIN HEARTBEAT KILL_PATTERN -- cmd...
run_stage() {
    local name="$1" stall="$2" hb="$3" killpat="$4"; shift 5
    [ -f "$S/$name.done" ] && return 0
    [ -f "$S/$name.FAILED" ] && return 1
    local slog="$W/slowsplit_logs/$name.log" try
    for try in 1 2 3; do
        say ">>> $name (try $try)  log: slowsplit_logs/$name.log"
        echo "===== $(date '+%F %H:%M:%S') try $try: $*" >> "$slog"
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
            touch "$S/$name.done"; say "<<< $name done"; return 0
        fi
        say "!! $name failed (rc=$rc, try $try/3)"
        sleep 30
    done
    touch "$S/$name.FAILED"; say "!! $name FAILED 3 times - moving on"
    return 1
}

stage_ok() {
    case "$1" in
        train_*)     local e=${1#train_}
                     [ -s "${e}_results.json" ] || return 1
                     if ! "$PY" check_weights_sane.py "$e" >> "$W/slowsplit_logs/$1.log" 2>&1; then
                         say "!! $e weights DIVERGED - moving run aside so it retrains from scratch"
                         mv "$RUNS/train_yolov8s_$e" "$RUNS/_diverged_$(date +%s)_$e"
                         mv "${e}_results.json" "slowsplit_logs/${e}_results.DIVERGED.json"
                         return 1
                     fi ;;
        mine)        for k in 0 1 2 3 4; do [ -s "hneg_selected_fold$k.json" ] || return 1; done ;;
        prep_hneg)   for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_hneg_clean_fold$k/data.yaml" ] || return 1; done ;;
        prep_art)    [ -s yolo_dataset_merged4s_hnegart_clean_fold4/data.yaml ] ;;
        eval_seeds*) [ -s eval_hneg_seeds.log ] ;;
        eval_folds)  [ -s eval_hneg_folds.log ] ;;





        prep)        for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_slowsplit_clean_fold$k/data.yaml" ] || return 1; done ;;
        eval_f)      [ -s eval_slowsplit_folds.log ] ;;
        eval_x)      [ -s eval_slowsplit_ext.log ] ;;
        infer)       for k in 0 1 2 3 4; do [ -s "eval_foldcache_rebuild_merged4s_slowsplit_cv$k.pkl" ] && [ -s "slowsplit_cache/merged4s_slowsplit_cv${k}_tuev.pkl" ] || return 1; done ;;
        *)           return 0 ;;
    esac
}

train() {   # train EXP
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
    run_stage "train_$1" 25 "stat -c %s train_logs_$1.log" "train_hardened.py --exp $1 --stage" \
        -- bash run_hardened.sh "$1"
}

say "================ slowsplit queue start (pid $$) ================"
prepf() { for k in 0 1 2 3 4; do "$PY" -u prep_fold_slowsplit.py --fold "$k" || return 1; done; }
export -f prepf; export PY
run_stage prep 30 "" "" -- bash -c prepf
for e in merged4s_slowsplit_cv0 merged4s_slowsplit_cv1 merged4s_slowsplit_cv2 merged4s_slowsplit_cv3 merged4s_slowsplit_cv4; do
    train "$e"
done
run_stage infer 60 "" "" -- "$PY" -u infer_slowsplit.py
run_stage eval_f 120 "" "" -- "$PY" -u eval_slowsplit.py --folds
run_stage eval_x 120 "" "" -- "$PY" -u eval_slowsplit_ext.py
touch "$S/ALL.done"
say "================ ALL SLOWSPLIT STAGES DONE ================"
