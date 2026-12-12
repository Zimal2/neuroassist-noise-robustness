#!/bin/bash
# Waits until run_after_extract.sh has verified extraction (it logs "DT + RF"), then trains all CNNs.
cd /home/ahmadsarmadali/Documents/neuro-assist-reproduce
log(){ echo "[$(date '+%F %T')] $*"; }
log "waiting for verified extraction"
until grep -q "DT + RF" work/after.log 2>/dev/null; do
  if grep -q "ERROR: extraction incomplete" work/after.log 2>/dev/null; then log "extraction incomplete, not training"; exit 1; fi
  sleep 120
done
for w in morl mexh gaus1 gaus2; do
  log "CNNs on $w"
  NA_GPU_MB=14000 .venv/bin/python -I repro/step3_dl.py --wavelets $w --models vgg16,googlenet,effnet --out dl_results_$w.json >> work/dl_$w.log 2>&1 || log "ERROR in CNN run for $w"
done
log "ALL CNN DONE"
