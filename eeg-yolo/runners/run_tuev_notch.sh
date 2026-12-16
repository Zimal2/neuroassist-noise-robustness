#!/bin/bash
# TUEV EXTERNAL TEST (step 1, no training)                     (2026-12-09)
#   build  build_tuev_notch.py  -> tuev_ext/ (render 518 TUEV EDFs, baseline render)
#   eval   eval_tuev_notch.py   -> eval_tuev_notch.log/.json (hneg + baseline, 5 fold models each)
# Separate from everything: new dirs/logs/state only. Unit: eeg-tuevnotch. 60 Hz notch variant.
set -u
W="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
cd "$W" || exit 1
PY="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python"
S="$W/tuevnotch_state"; LOG="$W/run_tuev_notch.log"
mkdir -p "$S" "$W/tuevnotch_logs"
export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg PYTHONUNBUFFERED=1 TUEV_WORKERS=6
say() { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG"; }
exec 9>"$S/lock"; flock -n 9 || exit 0
stage() {   # stage NAME OKFILE cmd...
    local name="$1" ok="$2"; shift 2
    [ -f "$S/$name.done" ] && return 0
    for try in 1 2 3; do
        say ">>> $name (try $try)"
        "$@" >> "$W/tuevnotch_logs/$name.log" 2>&1 && [ -s "$ok" ] && { touch "$S/$name.done"; say "<<< $name done"; return 0; }
        say "!! $name failed (try $try)"; sleep 30
    done
    touch "$S/$name.FAILED"; say "!! $name FAILED"; exit 1
}
say "==== tuev start ===="
stage build tuev_ext_notch/windows.json "$PY" -u build_tuev_notch.py
stage eval eval_tuev_notch.log "$PY" -u eval_tuev_notch.py
touch "$S/ALL.done"; say "==== ALL TUEV DONE ===="
