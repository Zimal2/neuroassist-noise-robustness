#!/bin/bash
# Supervisor for merged4s_m_cv4 (yolov8m, fold 4).
#
# Replaces run_tonight.sh for this experiment. The difference that matters:
# run_tonight.sh `rm -rf`'d the run dir on every attempt and refused to retry
# once a run had real progress, so the 2026-09-04 segfault at epoch 5 of 12 was
# unrecoverable. This RESUMES from weights/last.pt, so a crash costs one epoch.
#
# The machine has a confirmed RAM fault (memtest86+ errors, 2026-09-10). The
# design assumption here is that it WILL crash, repeatedly, and that the job has
# to survive that rather than avoid it.
#
#   HOST RAM   workers 12 -> 6; OMP/MKL threads pinned to 1 (torch otherwise
#              starts 16 OpenMP threads per dataloader worker); glibc arenas
#              capped at 2. The 2026-09-03 kernel trace was kswapd -> shrink_slab
#              -> ext4_es_scan, i.e. the fault fired under memory-reclaim
#              pressure, so holding RSS down is the actual mitigation.
#   CPU        taskset excludes CPUs 7 and 15, both threads of core 7, which
#              took ~2/3 of ~30 segfaults across unrelated programs. Costs ~6%.
#   VRAM       expandable_segments cuts allocator fragmentation. batch stays 32
#              (see the header of train_m_cv4_hardened.py for why) and steps down
#              to 16 only on a genuine CUDA OOM.
#   DISK       save_period=-1: no periodic 156 MB epoch checkpoints, only
#              best.pt + last.pt (+ a 156 MB verified last.pt.bak).
#
set -u
cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1

PY=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eegenv/bin/python
CPUS="0-6,8-14"
RUN=/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8m_merged4s_m_cv4
LOG=train_logs_merged4s_m_cv4_hardened.log
MAX_ATTEMPTS=40
STALL_LIMIT=6          # consecutive attempts with zero epoch progress = give up
BATCH=32

export QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

epochs_done() { [ -f "$RUN/results.csv" ] && echo $(( $(wc -l < "$RUN/results.csv") - 1 )) || echo 0; }

say() { echo "$*" | tee -a "$LOG"; }

say ""
say "==================================================================="
say "merged4s_m_cv4 hardened supervisor - started $(date '+%F %H:%M:%S')"
say "  target 12 epochs | already done: $(epochs_done) | batch $BATCH | workers 6"
say "  baseline to beat: yolov8s fold-4 TEST mAP50 0.4079"
say "==================================================================="

STALL=0
DONE=0
for ATTEMPT in $(seq 1 $MAX_ATTEMPTS); do
    BEFORE=$(epochs_done)
    if [ "$BEFORE" -ge 12 ]; then say ""; say ">>> 12/12 epochs already complete"; DONE=1; break; fi
    if grep -q "EarlyStopping" "$LOG" 2>/dev/null; then say ""; say ">>> already early-stopped at $BEFORE epochs"; DONE=1; break; fi

    say ""
    say "--- attempt $ATTEMPT  $(date '+%F %H:%M:%S')  (epochs done: $BEFORE/12, batch $BATCH) ---"
    taskset -c "$CPUS" "$PY" -u train_m_cv4_hardened.py --stage train --batch "$BATCH" >> "$LOG" 2>&1
    RC=$?
    AFTER=$(epochs_done)

    # Completion is rc=0, NOT "reached epoch 12". patience=4 means the run can
    # legitimately stop early - the yolov8s baseline on this same fold stopped
    # at epoch 9 with its best at epoch 5. Treating <12 epochs as failure would
    # make the supervisor resume a finished run until the stall guard fired,
    # and skip the evaluation stage entirely.
    if [ "$RC" -eq 0 ]; then
        if tail -n 400 "$LOG" | grep -q "EarlyStopping"; then
            say ">>> training COMPLETE (early stop) at $(date '+%F %H:%M:%S') - $AFTER epochs, patience 4 exhausted"
        else
            say ">>> training COMPLETE at $(date '+%F %H:%M:%S') - $AFTER/12 epochs"
        fi
        DONE=1; break
    fi

    # rc=3 means the script found no loadable checkpoint and refused to wipe the
    # run. Retrying cannot help; that needs a human.
    if [ "$RC" -eq 3 ]; then
        say "!! no loadable checkpoint - stopping. Every fallback (last/bak/best/epoch0) failed to load."
        break
    fi

    if tail -n 400 "$LOG" | grep -qi "CUDA out of memory"; then
        if [ "$BATCH" -gt 16 ]; then
            BATCH=16
            say "!! CUDA OOM -> stepping batch 32 -> 16 for the remaining epochs (recorded; nominal batch stays 64 via accumulate)"
        else
            say "!! CUDA OOM at batch 16 - something else is holding VRAM:"
            nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>&1 | tee -a "$LOG"
        fi
    fi

    GAIN=$(( AFTER - BEFORE ))
    if [ "$GAIN" -gt 0 ]; then
        STALL=0
        say "!! crashed rc=$RC, but gained $GAIN epoch(s) ($BEFORE -> $AFTER). Resuming."
    else
        STALL=$(( STALL + 1 ))
        say "!! crashed rc=$RC with no epoch progress (stall $STALL/$STALL_LIMIT)"
        if [ "$STALL" -ge "$STALL_LIMIT" ]; then
            say "!! $STALL_LIMIT attempts in a row made no progress - stopping rather than looping forever."
            break
        fi
    fi
    sync
    sleep $(( 15 + STALL * 15 ))
done

if [ "$DONE" -eq 1 ]; then
    say ""
    say "--- test-set evaluation  $(date '+%F %H:%M:%S') ---"
    for E in 1 2 3; do
        taskset -c "$CPUS" "$PY" -u train_m_cv4_hardened.py --stage eval --batch 16 >> "$LOG" 2>&1 && break
        say "!! eval attempt $E failed, retrying"; sleep 20
    done
    rm -f "$RUN/weights/epoch0.pt" "$RUN/weights/last.pt.bak"
    say "    (removed epoch0.pt + last.pt.bak: 312 MB reclaimed, best.pt/last.pt kept)"
fi

say ""
say "=== supervisor finished $(date '+%F %H:%M:%S') | epochs $(epochs_done)/12 ==="
[ -f merged4s_m_cv4_results.json ] && say "--- results ---" && cat merged4s_m_cv4_results.json | tee -a "$LOG"
