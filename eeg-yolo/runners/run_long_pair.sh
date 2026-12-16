#!/bin/bash
# yolov8s then yolov8m, 25 epochs each, identical settings, no early stopping.
# yolov8s runs FIRST: it is the cheaper run and the reference curve, so the
# whole pipeline is validated before ~11 h is committed to yolov8m.
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
echo "=== LONG PAIR START $(date '+%F %H:%M:%S') ==="
for EXP in merged4s_long_s_cv4 merged4s_long_m_cv4; do
    echo ""; echo "########## $EXP  $(date '+%F %H:%M:%S') ##########"
    bash run_hardened.sh "$EXP"
done
echo ""; echo "=== LONG PAIR DONE $(date '+%F %H:%M:%S') ==="
/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python compare_long_pair.py
