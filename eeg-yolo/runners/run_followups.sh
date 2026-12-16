#!/bin/bash
# =============================================================================
# FOLLOW-UPS ON THE NEW DATA VERSION - one job at a time      (2026-11-28)
# =============================================================================
#   prep      yolo_dataset_merged4s_noneg_clean_fold{0..4}   (symlinks, minutes)
#   fold 4    no-neg seeds 0/101/202 + baseline seeds 101/202  (5 trainings)
#   eval      eval_followups.py --seeds   -> eval_followups_seeds.log
#   audit     build_audit_queue.py + render_audit_windows.py  -> audit_windows/
#             (96 blind windows: are no-neg's extra firings real events?)
#   folds     no-neg folds 0-3, seed 0                         (4 trainings)
#   eval      eval_followups.py --folds   -> eval_followups_folds.log
#
# No-neg recipe = old design (prep_fold_noneg.py) with epochs 23 / patience 0,
# the step match on this data (EEG_NONEG_EPOCHS). Baseline seeds use the
# baseline recipe unchanged. Loader workers 8 (oomd, see trainYolo.py).
#
# NEVER STOPS THE QUEUE: a stage is retried up to 3 times in place, then marked
# followup_state/<stage>.FAILED and the queue moves on; the evals report any
# run that is missing. Done stages leave followup_state/<stage>.done and are
# skipped on restart. Restart:
#   systemctl --user reset-failed eeg-followups; systemd-run --user \
#     --unit=eeg-followups --collect --working-directory="$PWD" /bin/bash run_followups.sh
# Status: bash followups_status.sh      NEVER edit this file while it runs.
# =============================================================================
set -u
W="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
cd "$W" || exit 1
ROOT="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main"
PY="$ROOT/eegenv/bin/python"
RUNS="$ROOT/eeg_yolo_runs"
S="$W/followup_state"
LOG="$W/run_followups.log"
mkdir -p "$S" "$W/followup_logs"
export PATH="$ROOT/eegenv/bin:$PATH"
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTHONUNBUFFERED=1
export EEG_LABEL_PARSER=loadWindows_prefix_20260924
export EEG_TRAIN_WORKERS=6   # 8 still hit oomd on 2026-11-28 11:20 (tracker-extract indexing the JPEG corpus)
export EEG_NONEG_EPOCHS=23

say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }

exec 9>"$S/lock"
flock -n 9 || { echo "[$(date '+%F %H:%M:%S')] another copy is running - exit" >> "$LOG"; exit 0; }
pgrep -f "run_rebuild_pipeline.sh" > /dev/null && { say "rebuild pipeline still running - exit"; exit 0; }

# run_stage NAME STALL_MIN HEARTBEAT KILL_PATTERN -- cmd...
run_stage() {
    local name="$1" stall="$2" hb="$3" killpat="$4"; shift 5
    [ -f "$S/$name.done" ] && return 0
    [ -f "$S/$name.FAILED" ] && return 1
    local slog="$W/followup_logs/$name.log" try
    for try in 1 2 3; do
        say ">>> $name (try $try)  log: followup_logs/$name.log"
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
        prep_noneg)  for k in 0 1 2 3 4; do [ -s "yolo_dataset_merged4s_noneg_clean_fold$k/data.yaml" ] || return 1; done ;;
        train_*)     local e=${1#train_}
                     [ -s "${e}_results.json" ] || return 1
                     if ! "$PY" check_weights_sane.py "$e" >> "$W/followup_logs/$1.log" 2>&1; then
                         say "!! $e weights DIVERGED - moving run aside so it retrains from scratch"
                         mv "$RUNS/train_yolov8s_$e" "$RUNS/_diverged_$(date +%s)_$e"
                         mv "${e}_results.json" "followup_logs/${e}_results.DIVERGED.json"
                         return 1
                     fi ;;
        eval_seeds)  [ -s eval_followups_seeds.log ] ;;
        eval_folds)  [ -s eval_followups_folds.log ] ;;
        audit)       [ -s audit_windows/REVIEW_SHEET.csv ] ;;
        *)           return 0 ;;
    esac
}

train() {   # train EXP
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader >> "$LOG" 2>&1
    run_stage "train_$1" 25 "stat -c %s train_logs_$1.log" "train_hardened.py --exp $1 --stage" \
        -- bash run_hardened.sh "$1"
}

say "================ follow-ups start (pid $$) ================"

prep() { for k in 4 0 1 2 3; do
             [ -s "yolo_dataset_merged4s_noneg_clean_fold$k/data.yaml" ] || "$PY" -u prep_fold_noneg.py --fold "$k" || return 1
         done; }
export -f prep; export PY
run_stage prep_noneg 20 "" "" -- bash -c prep

for e in merged4s_noneg_cv4 merged4s_noneg_s101_cv4 merged4s_noneg_s202_cv4 merged4s_s101_cv4 merged4s_s202_cv4; do
    train "$e"
done
run_stage eval_seeds 30 "" "" -- "$PY" -u eval_followups.py --seeds

audit() { "$PY" -u build_audit_queue.py && "$PY" -u render_audit_windows.py; }
export -f audit
run_stage audit 30 "" "" -- bash -c audit

for k in 0 1 2 3; do
    train "merged4s_noneg_cv$k"
done
run_stage eval_folds 40 "" "" -- "$PY" -u eval_followups.py --folds

touch "$S/ALL.done"
say "================ ALL FOLLOW-UPS DONE ================"
say "results: eval_followups_seeds.log, eval_followups_folds.log, audit_windows/"
