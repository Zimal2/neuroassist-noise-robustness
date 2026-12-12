#!/bin/bash
# Follow-up reruns: (A) ML with the authors' exact 2-45 Hz features, (B) ML with symmetric
# preprocessing, (C) Morlet CNNs with symmetric preprocessing. Log: work/rerun.log
cd /home/ahmadsarmadali/Documents/neuro-assist-reproduce
PY=".venv/bin/python -I"
log(){ echo "[$(date '+%F %T')] $*"; }
BIG=$(cat work/files_big.txt)

log "step4 on all but the 6 huge records (6 workers)"
for try in 1 2 3; do
  $PY repro/step4_rerun.py --jobs 6 --exclude $BIG >> work/step4.log 2>&1 && break
  log "main run failed (try $try), retrying in 2 min"; sleep 120
done
log "step4 on the 6 huge records (2 workers)"
for try in 1 2 3; do
  $PY repro/step4_rerun.py --jobs 2 --files $BIG >> work/step4.log 2>&1 && break
  log "big run failed (try $try), retrying in 2 min"; sleep 120
done
find work_ml_exact work_ml_sym work_cnn_sym -name '*.tmp*' -delete
n=$(ls work_rerun_done | wc -l); log "records done: $n/887"
if [ "$n" -lt 887 ]; then log "ERROR: rerun extraction incomplete, stopping"; exit 1; fi
$PY repro/step4_rerun.py --link-normal >> work/step4.log 2>&1
for s in train valid test; do
  echo "sym morl $s N=$(ls work_cnn_sym/images/morl/$s/Normal | wc -l) SW=$(ls "work_cnn_sym/images/morl/$s/Slowing Waves" | wc -l) SSW=$(ls "work_cnn_sym/images/morl/$s/Spike and Sharp waves" | wc -l)"
done

log "CNNs (morl, symmetric) started on GPU"
( NA_WORK=$PWD/work_cnn_sym NA_GPU_MB=14000 $PY repro/step3_dl.py --wavelets morl --models vgg16,googlenet,effnet \
    --out dl_results_morl.json >> work/dl_sym_morl.log 2>&1 && log "CNN sym DONE" || log "ERROR in CNN sym" ) &

for v in exact sym; do
  ( export NA_WORK=$PWD/work_ml_$v
    $PY repro/step2_ml.py --models dt,rf --out ml_results_dt_rf.json >> work/ml_$v.log 2>&1 && log "ML $v DT + RF DONE" || log "ERROR ML $v DT/RF"
    for w in mexh morl gaus1 gaus2; do
      $PY repro/step2_ml.py --models svm --wavelets $w --out ml_results_svm_$w.json > work/svm_${v}_$w.log 2>&1 &
    done
    wait; log "ML $v SVM DONE" ) &
done
wait
log "ALL RERUNS DONE"
