#!/bin/bash
# Generalised crash supervisor:  ./run_hardened.sh <experiment>
#
# Supersedes run_m_cv4_hardened.sh (single-experiment) and run_tonight.sh (which
# rm -rf'd the run dir every attempt and refused to retry after real progress,
# making the 2026-09-04 epoch-5 segfault unrecoverable).
#
#   HOST RAM  OMP/MKL threads pinned to 1 - torch otherwise starts 16 OpenMP
#             threads PER dataloader worker; glibc arenas capped at 2. The
#             2026-09-03 kernel trace was kswapd -> shrink_slab -> ext4_es_scan,
#             i.e. the fault fires under memory-reclaim pressure, so holding RSS
#             down is the actual mitigation, not just good manners.
#   CPU       taskset excludes CPUs 7 and 15 (both threads of core 7), which
#             took ~2/3 of ~30 segfaults across unrelated programs. ~6% slower.
#   VRAM      expandable_segments cuts allocator fragmentation.
#   DISK      save_period=-1 in train_hardened.py: no periodic 156 MB epoch
#             checkpoints, only best.pt + last.pt (+ a verified last.pt.bak).
#
# Completion is rc=0, NOT "reached the final epoch": with patience>0 a run can
# legitimately stop early, and treating that as failure makes the supervisor
# resume a finished run until the stall guard fires - and skip evaluation.
set -u
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1

EXP="${1:?usage: run_hardened.sh <experiment>}"
PY=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python
CPUS="0-6,8-14"
LOG="train_logs_${EXP}.log"
MAX_ATTEMPTS=60
STALL_LIMIT=6

export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN=$("$PY" - "$EXP" <<'PYEOF'
import sys
sys.argv = ["trainYolo.py", sys.argv[1]]
import contextlib, io, os
with contextlib.redirect_stdout(io.StringIO()):
    import trainYolo as T
print(os.path.join(T.PROJECT_DIR, f"train_{T.MODEL_SIZE}_{sys.argv[1]}"))
PYEOF
)
R="$RUN/results.csv"
epochs_done() { [ -f "$R" ] && echo $(( $(wc -l < "$R") - 1 )) || echo 0; }
say() { echo "$*" | tee -a "$LOG"; }

say ""
say "==================================================================="
say "$EXP - hardened supervisor - $(date '+%F %H:%M:%S')"
say "  run dir: $RUN"
say "  epochs already done: $(epochs_done)"
say "==================================================================="

STALL=0; DONE=0
for ATTEMPT in $(seq 1 $MAX_ATTEMPTS); do
    BEFORE=$(epochs_done)
    say ""
    say "--- attempt $ATTEMPT  $(date '+%F %H:%M:%S')  (epochs done: $BEFORE) ---"
    taskset -c "$CPUS" "$PY" -u train_hardened.py --exp "$EXP" --stage train >> "$LOG" 2>&1
    RC=$?
    AFTER=$(epochs_done)

    if [ "$RC" -eq 0 ]; then
        if tail -n 400 "$LOG" | grep -q "EarlyStopping"; then
            say ">>> TRAINING COMPLETE (early stop) $(date '+%F %H:%M:%S') - $AFTER epochs"
        else
            say ">>> TRAINING COMPLETE $(date '+%F %H:%M:%S') - $AFTER epochs"
        fi
        DONE=1; break
    fi
    if [ "$RC" -eq 4 ]; then say "!! unrecoverable (rc=4)"; break; fi

    if tail -n 400 "$LOG" | grep -qi "CUDA out of memory"; then
        say "!! CUDA OOM - other GPU tenants:"
        nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>&1 | tee -a "$LOG"
    fi

    GAIN=$(( AFTER - BEFORE ))
    if [ "$GAIN" -gt 0 ]; then
        STALL=0
        say "!! crashed rc=$RC after gaining $GAIN epoch(s) ($BEFORE -> $AFTER). Resuming."
    else
        STALL=$(( STALL + 1 ))
        say "!! crashed rc=$RC with no progress (stall $STALL/$STALL_LIMIT)"
        [ "$STALL" -ge "$STALL_LIMIT" ] && { say "!! $STALL_LIMIT no-progress attempts - stopping."; break; }
    fi
    sync; sleep $(( 15 + STALL * 15 ))
done

if [ "$DONE" -eq 1 ]; then
    say ""
    say "--- evaluation $(date '+%F %H:%M:%S') ---"
    for E in 1 2 3 4; do
        taskset -c "$CPUS" "$PY" -u train_hardened.py --exp "$EXP" --stage eval >> "$LOG" 2>&1 && break
        say "!! eval attempt $E failed (this box segfaults during eval too), retrying"; sleep 20
    done
    rm -f "$RUN/weights/last.pt.bak"
fi
say ""
say "=== $EXP finished $(date '+%F %H:%M:%S') | epochs $(epochs_done) ==="
