# EEG -> YOLO project environment.   source this before running anything:
#
#     cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
#     source env.sh
#     python3 verify_env.py
#
# Why this exists: every script in the project calls a bare `python3`, and on
# this machine bare `python3` is Anaconda's 3.13 interpreter, which has no
# torch. Activating the venv puts the right interpreter first on PATH, so no
# script needs editing.

export EEG_VENV="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv"
# shellcheck disable=SC1091
source "$EEG_VENV/bin/activate"

# PROJECT_NOTES.md gotcha #6: OpenCV's Qt plugin aborts at the C level during
# plotting - after evaluation, so results survive but the process dies past
# Python's try/except. It killed folds 2 and 3 once. The venv ships
# opencv-python-headless (no Qt plugin at all), and these two make matplotlib
# and Qt headless as well, so the failure mode cannot recur.
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg

# The corpora and the run outputs, for scripts and for copy-paste.
export EEG_ROOT="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK"
export EEG_RUNS="/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
export NMT_EVENTS="/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view"
export NMT_4K="/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG"

echo "EEG env active: $(python3 --version 2>&1) at $(command -v python3)"
