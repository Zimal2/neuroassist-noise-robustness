#!/bin/bash
# Chained after step-1: big records -> sanity counts -> DT/RF -> full SVM (4 wavelets in parallel).
cd /home/ahmadsarmadali/Documents/neuro-assist-reproduce
PY=".venv/bin/python -I"
log(){ echo "[$(date '+%F %T')] $*"; }

log "waiting for main extraction unit"
while true; do
  st=$(systemctl --user is-active neuroassist-step1)
  [ "$st" != active ] && [ "$st" != activating ] && break
  sleep 60
done
log "main extraction ended: result=$(systemctl --user show neuroassist-step1 -p Result --value) done=$(ls work/done | wc -l)"

log "step1 on the 6 huge records (2 workers)"
for try in 1 2 3; do
  $PY repro/step1_extract.py --jobs 2 --files $(cat work/files_big.txt) >> work/step1_big.log 2>&1 && break
  log "big-record run failed (try $try), retrying in 2 min"; sleep 120
done
find work/images work/features -name '*.tmp*' -delete
log "records done: $(ls work/done | wc -l)/887"
if [ "$(ls work/done | wc -l)" -lt 887 ]; then log "ERROR: extraction incomplete, stopping before ML"; exit 1; fi

log "image counts per wavelet/split/class (paper Table 2 is per split, before the 15% re-split)"
for w in mexh morl gaus1 gaus2; do for s in train valid test; do
  echo "$w $s N=$(ls work/images/$w/$s/Normal | wc -l) SW=$(ls "work/images/$w/$s/Slowing Waves" | wc -l) SSW=$(ls "work/images/$w/$s/Spike and Sharp waves" | wc -l)"
done; done

log "DT + RF, all wavelets"
$PY repro/step2_ml.py --models dt,rf --out ml_results_dt_rf.json || log "ERROR in DT/RF"

log "full SVM (no subsampling), one process per wavelet"
for w in mexh morl gaus1 gaus2; do
  $PY repro/step2_ml.py --models svm --wavelets $w --out ml_results_svm_$w.json > work/svm_$w.log 2>&1 &
done
wait
log "ALL ML DONE"
