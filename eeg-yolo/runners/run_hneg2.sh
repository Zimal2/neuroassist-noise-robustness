#!/bin/bash
# =============================================================================
# HARD-NEGATIVE ROUND 2 + RECORDING GATE                      (2026-12-01)
# =============================================================================
#   gate    postprocess_eval.py on hneg (CPU, saved predictions) -> postprocess_eval_hneg.log
#   mine2   EEG_MINE_ROUND=2: merged4s_hneg_cv{k} mines NEW hard negatives from the
#           same NMT-4K normal train windows (round-1 picks excluded) -> hneg2_selected_fold{k}.json
#   prep2   yolo_dataset_merged4s_hneg2_clean_fold{k} = hneg train + round-2 hard
#   train   merged4s_hneg2_cv4, cv0..cv3 (seed 0, step-matched epochs, workers 4)
#   eval2   EEG_HNEG2=1 eval_hneg.py --folds -> eval_hneg2_folds.log
#   gate2   postprocess_eval.py on hneg2 -> postprocess_eval_hneg2.log
# Same never-stop / retry / restart design as run_hneg.sh. Unit: eeg-hneg2.
# =============================================================================
set -u
W="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
cd "$W" || exit 1
ROOT="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main"
PY="$ROOT/eegenv/bin/python"
RUNS="$ROOT/eeg_yolo_runs"
S="$W/hneg2_state"
LOG="$W/run_hneg2.log"
mkdir -p "$S" "$W/hneg2_logs"
export PATH="$ROOT/eegenv/bin:$PATH"
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTHONUNBUFFERED=1
export EEG_LABEL_PARSER=loadWindows_prefix_20260924
export EEG_TRAIN_WORKERS=4   # 6 hit oomd 2026-11-29 22:06 (end of hneg epoch 1, cold page cache); 8 hit it 2026-11-28 (tracker)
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
    local slog="$W/hneg2_logs/$name.log" try
    for try in 1 2 3; do
        say ">>> $name (try $try)  log: hneg2_logs/$name.log"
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
                     if ! "$PY" check_weights_sane.py "$e" >> "$W/hneg2_logs/$1.log" 2>&1; then
                         say "!! $e weights DIVERGED - moving run aside so it retrains from scratch"
                         mv "$RUNS/train_yolov8s_$e" "$RUNS/_diverged_$(date +%s)_$e"
                         mv "${e}_results.json" "hneg2_logs/${e}_results.DIVERGED.json"
                         return 1
                     fi ;;
        mine)        for k in 0 1 2 3 4; do [ -s "hneg_selected_fold$k.json" ] || return 1; done ;;
        prep_hneg)   for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_hneg_clean_fold$k/data.yaml" ] || return 1; done ;;
        prep_art)    [ -s yolo_dataset_merged4s_hnegart_clean_fold4/data.yaml ] ;;
        eval_seeds*) [ -s eval_hneg_seeds.log ] ;;
        eval_folds)  [ -s eval_hneg_folds.log ] ;;
        gate)        [ -s postprocess_eval_hneg.log ] ;;
        mine2)       for k in 0 1 2 3 4; do [ -s "hneg2_selected_fold$k.json" ] || return 1; done ;;
        prep2)       for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_hneg2_clean_fold$k/data.yaml" ] || return 1; done ;;
        eval2)       [ -s eval_hneg2_folds.log ] ;;
        gate2)       [ -s postprocess_eval_hneg2.log ] ;;
        *)           return 0 ;;
    esac
}

train() {   # train EXP
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
    run_stage "train_$1" 25 "stat -c %s train_logs_$1.log" "train_hardened.py --exp $1 --stage" \
        -- bash run_hardened.sh "$1"
}

say "================ hneg2 queue start (pid $$) ================"
run_stage gate 60 "" "" -- env EEG_PP_ARMS=hneg "$PY" -u postprocess_eval.py
run_stage mine2 30 "" "" -- env EEG_MINE_ROUND=2 "$PY" -u mine_hard_negatives.py
prep2() { for k in 4 0 1 2 3; do "$PY" -u prep_fold_hneg.py --fold "$k" --round2 || return 1; done; }
export -f prep2; export PY
run_stage prep2 30 "" "" -- bash -c prep2
for e in merged4s_hneg2_cv4 merged4s_hneg2_cv0 merged4s_hneg2_cv1 merged4s_hneg2_cv2 merged4s_hneg2_cv3; do
    train "$e"
done
run_stage eval2 60 "" "" -- env EEG_HNEG2=1 "$PY" -u eval_hneg.py --folds
run_stage gate2 60 "" "" -- env EEG_PP_ARMS=hneg2 "$PY" -u postprocess_eval.py
touch "$S/ALL.done"
say "================ ALL HNEG2 STAGES DONE ================"
say "results: postprocess_eval_hneg.log, eval_hneg2_folds.log, postprocess_eval_hneg2.log"
