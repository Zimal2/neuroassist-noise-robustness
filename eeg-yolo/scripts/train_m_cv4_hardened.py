"""
merged4s_m_cv4 (yolov8m, fold 4) - crash-hardened, resume-capable runner.

WHY THIS EXISTS
---------------
`run_tonight.sh` launched this experiment on 2026-09-03. It reached epoch 5 of
12 and died with `DataLoader worker killed by signal: Segmentation fault` - the
machine's intermittent memory fault (PROJECT_NOTES SS 6.2h), later confirmed by
memtest86+. run_tonight.sh could not recover from that, for two reasons:

  * it `rm -rf`'d the run directory before every attempt, so a partial run was
    always thrown away rather than continued, and
  * it deliberately refused to retry once a run had produced >2 epochs, to avoid
    burning hours re-running from zero.

Together those meant a crash at epoch 5 was terminal. This script instead
RESUMES from `weights/last.pt`, so a crash costs at most one epoch (~30 min),
never the whole run.

WHAT IS DELIBERATELY UNCHANGED
------------------------------
`batch` stays 32 and `imgsz` stays 640. This experiment exists specifically to
re-test yolov8m at a batch size that is NOT VRAM-starved - the old "yolov8m is
worse" verdict was confounded by the 10 GB card forcing batch <= 4-6, which
diverges on its own. It is also the batch the yolov8s baseline (test mAP50
0.4079) was trained at. Lowering it to save VRAM would re-introduce the exact
confound the run is meant to remove, so batch drops to 16 ONLY on a real CUDA
OOM, and the fallback is recorded in the log.

MEMORY REDUCTIONS (all safe to change on resume - ultralytics' check_resume
allows exactly these keys "to reduce memory on resume")
-------------------------------------------------------
  workers 12 -> 6   Each worker is a fork holding the 31 MB label cache plus its
                    own arenas. 12 was chosen when mosaic was ON and each sample
                    cost 4 image loads; close_mosaic=10 with epochs=12 means
                    mosaic has been OFF since epoch 3, so a sample is now 1 JPEG
                    and 6 workers feed batch 32 comfortably on NVMe.
  save_period -1    No periodic epoch checkpoints. Each yolov8m checkpoint is
                    156 MB; best.pt + last.pt are all that resume needs.
  cache=False       Never memory-cache the 139,628-image train split.

Set by the supervisor, not here: OMP/MKL_NUM_THREADS=1 (torch otherwise spawns
16 OpenMP threads per worker), MALLOC_ARENA_MAX=2, and
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

CORRUPTION SAFETY
-----------------
The faulty RAM is known to have written 5 corrupt JPEGs to disk, so a checkpoint
written during a bad burst cannot be assumed good. Every checkpoint is verified
by actually torch.load-ing it before it is trusted, a verified `last.pt` is
mirrored to `last.pt.bak` before each attempt, and resume falls back
last.pt -> last.pt.bak -> best.pt -> epoch0.pt.

Usage:  python3 train_m_cv4_hardened.py --stage train [--batch 32]
        python3 train_m_cv4_hardened.py --stage eval
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

RUN_DIR = Path("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8m_merged4s_m_cv4")
WEIGHTS = RUN_DIR / "weights"
DATA = "yolo_dataset_merged4s_clean_fold4/data.yaml"
IMGSZ = 640
WORKERS = 6

# Baseline this run has to beat, from run_tonight.sh:
#   yolov8s fold-4 TEST mAP50 0.4079 / mAP50-95 0.2730


def verify(path):
    """Return the checkpoint's epoch if it loads cleanly, else None.

    A plain os.path.exists() is not enough on this machine: a checkpoint can be
    the right size and still be garbage, because the RAM fault corrupts data on
    the way to disk. Loading it is the only real test.
    """
    import torch
    if not path.exists():
        return None
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ep = ck.get("epoch")
        del ck
        return ep
    except Exception as e:
        print(f"  !! {path.name} is CORRUPT ({type(e).__name__}: {e})", flush=True)
        return None


def pick_resume_point():
    """Newest checkpoint that actually loads. Returns (path, epoch) or (None, None)."""
    for name in ("last.pt", "last.pt.bak", "best.pt", "epoch0.pt"):
        p = WEIGHTS / name
        ep = verify(p)
        if ep is not None:
            print(f"  resume point: {name} (epoch {ep}, 0-indexed)", flush=True)
            return p, ep
    return None, None


def stage_train(batch):
    from ultralytics import YOLO

    ckpt, ep = pick_resume_point()
    if ckpt is None:
        print("!! No loadable checkpoint. Refusing to silently restart from "
              "scratch - that would discard 5 completed epochs. Delete the run "
              "directory by hand if a fresh start is really what you want.",
              flush=True)
        return 3

    # Mirror a verified last.pt so the next attempt still has a good resume
    # point even if this attempt is killed mid-write.
    if ckpt.name == "last.pt":
        try:
            shutil.copy2(ckpt, WEIGHTS / "last.pt.bak")
        except Exception as e:
            print(f"  (could not refresh last.pt.bak: {e})", flush=True)

    print(f"  resuming at epoch {ep + 2} of 12, batch={batch}, workers={WORKERS}",
          flush=True)

    model = YOLO(str(ckpt))
    # resume MUST be the explicit path. Passing resume=True makes ultralytics
    # call get_latest_run(), which globs for the most recent last.pt anywhere
    # under runs/ and can silently resume a DIFFERENT experiment.
    model.train(
        resume=str(ckpt),
        batch=batch,
        workers=WORKERS,
        cache=False,
        save_period=-1,
        plots=True,
    )
    return 0


def stage_eval(batch):
    """Test-set evaluation, in its own process.

    Kept separate from training on purpose: ultralytics' end-of-run plotting
    goes through pandas, which has crashed on this box's NumPy2 ABI before. If
    that takes the training process down, the trained weights still exist and
    this stage still produces the number.
    """
    import json
    from ultralytics import YOLO

    best = WEIGHTS / "best.pt"
    if verify(best) is None:
        print("!! best.pt missing or corrupt - cannot evaluate", flush=True)
        return 4

    model = YOLO(str(best))
    out = {}
    for split in ("val", "test"):
        r = model.val(data=DATA, imgsz=IMGSZ, batch=batch, device=0,
                      iou=0.6, split=split, verbose=True)
        out[split] = {
            "mAP50": float(r.box.map50),
            "mAP50-95": float(r.box.map),
            "precision": float(r.box.mp),
            "recall": float(r.box.mr),
            "per_class_AP50": {n: float(v) for n, v in
                               zip(r.names.values(), r.box.ap50)},
        }
        print(f"\n{split.upper()}: mAP50 {out[split]['mAP50']:.4f}  "
              f"mAP50-95 {out[split]['mAP50-95']:.4f}", flush=True)

    out["baseline_yolov8s_fold4_test"] = {"mAP50": 0.4079, "mAP50-95": 0.2730}
    out["delta_test_mAP50"] = out["test"]["mAP50"] - 0.4079
    with open("merged4s_m_cv4_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nwrote merged4s_m_cv4_results.json", flush=True)
    print(f"vs yolov8s baseline 0.4079 -> delta {out['delta_test_mAP50']:+.4f}",
          flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("train", "eval"), required=True)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    os.chdir("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK")
    sys.exit(stage_train(a.batch) if a.stage == "train" else stage_eval(a.batch))
