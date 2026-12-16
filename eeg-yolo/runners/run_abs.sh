#!/bin/bash
# =============================================================================
# ABSOLUTE-AMPLITUDE RECALL EXPERIMENT                        (2026-12-02)
# =============================================================================
#   render   build_merged_dataset.py --absamp -> eeg_images_merged4s_abs (~32 GB)
#   prep     prep_fold_abs.py folds 4,0,1,2,3 (hneg datasets, abs images)
#   train    merged4s_abshneg_cv4 / _s101_cv4 / _s202_cv4  (screen)
#   eval_s   eval_abs.py --seeds -> eval_abs_seeds.log ; writes abs_state/SCREEN_FAILED
#            if abs does not beat hneg (then the queue stops - no 5-fold run)
#   train    merged4s_abshneg_cv0..cv3 ; eval_f  eval_abs.py --folds -> eval_abs_folds.log
# Same never-stop / retry / restart design as run_hneg.sh. Unit: eeg-abs.
# =============================================================================
set -u
W="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
cd "$W" || exit 1
ROOT="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main"
PY="$ROOT/eegenv/bin/python"
RUNS="$ROOT/eeg_yolo_runs"
S="$W/abs_state"
LOG="$W/run_abs.log"
mkdir -p "$S" "$W/abs_logs"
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
    local slog="$W/abs_logs/$name.log" try
    for try in 1 2 3; do
        say ">>> $name (try $try)  log: abs_logs/$name.log"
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
                     if ! "$PY" check_weights_sane.py "$e" >> "$W/abs_logs/$1.log" 2>&1; then
                         say "!! $e weights DIVERGED - moving run aside so it retrains from scratch"
                         mv "$RUNS/train_yolov8s_$e" "$RUNS/_diverged_$(date +%s)_$e"
                         mv "${e}_results.json" "abs_logs/${e}_results.DIVERGED.json"
                         return 1
                     fi ;;
        mine)        for k in 0 1 2 3 4; do [ -s "hneg_selected_fold$k.json" ] || return 1; done ;;
        prep_hneg)   for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_hneg_clean_fold$k/data.yaml" ] || return 1; done ;;
        prep_art)    [ -s yolo_dataset_merged4s_hnegart_clean_fold4/data.yaml ] ;;
        eval_seeds*) [ -s eval_hneg_seeds.log ] ;;
        eval_folds)  [ -s eval_hneg_folds.log ] ;;





        render)      [ -s eeg_data/merged_build4s_abs_report.json ] ;;
        prep)        for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_abshneg_clean_fold$k/data.yaml" ] || return 1; done ;;
        eval_s)      [ -s eval_abs_seeds.log ] ;;
        eval_f)      [ -s eval_abs_folds.log ] ;;
        *)           return 0 ;;
    esac
}

train() {   # train EXP
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
    run_stage "train_$1" 25 "stat -c %s train_logs_$1.log" "train_hardened.py --exp $1 --stage" \
        -- bash run_hardened.sh "$1"
}

say "================ abs queue start (pid $$) ================"
run_stage render 30 "" "" -- "$PY" -u build_merged_dataset.py --absamp --workers 8
prepf() { for k in 4 0 1 2 3; do "$PY" -u prep_fold_abs.py --fold "$k" || return 1; done; }
export -f prepf; export PY
run_stage prep 30 "" "" -- bash -c prepf
for e in merged4s_abshneg_cv4 merged4s_abshneg_s101_cv4 merged4s_abshneg_s202_cv4; do
    train "$e"
done
run_stage eval_s 90 "" "" -- "$PY" -u eval_abs.py --seeds
if [ -f "$S/SCREEN_FAILED" ]; then
    say "!! screen failed (see eval_abs_seeds.log) - not running the 5 folds"
    touch "$S/ALL.done"; exit 0
fi
for e in merged4s_abshneg_cv0 merged4s_abshneg_cv1 merged4s_abshneg_cv2 merged4s_abshneg_cv3; do
    train "$e"
done
run_stage eval_f 90 "" "" -- "$PY" -u eval_abs.py --folds
touch "$S/ALL.done"
say "================ ALL ABS STAGES DONE ================"
