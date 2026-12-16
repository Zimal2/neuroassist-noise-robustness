"""
Crash-hardened trainer for ANY trainYolo.py experiment on this machine.

Generalises train_m_cv4_hardened.py (which could only resume one specific run).
The machine has a confirmed RAM fault - memtest86+ errors, 2026-09-10 - so the
design assumption is that long jobs WILL die repeatedly and must survive it.

  fresh start   no loadable checkpoint in the run dir -> train from the
                experiment's config, imported from trainYolo.py so the
                hyperparameters cannot drift from the canonical definition.
  resume        a loadable checkpoint exists -> continue from it. A crash then
                costs one epoch, not the whole run.
  verify        every checkpoint is torch.load-ed before being trusted; a
                verified last.pt is mirrored to last.pt.bak; resume falls back
                last.pt -> last.pt.bak -> best.pt.

Memory overrides vs trainYolo.py (ultralytics' check_resume whitelists exactly
these "to reduce memory on resume", so they are also safe mid-run):
  save_period 10 -> -1   no periodic 156 MB checkpoints, only best.pt + last.pt
  cache=False            never memory-cache a 139k-image split
  workers                taken from the experiment definition
Everything that affects the RESULT - model, data, imgsz, batch, epochs,
patience, seed, augmentation, losses, optimizer - comes from trainYolo.py
unchanged.

Usage:  python3 train_hardened.py --exp <name> --stage train
        python3 train_hardened.py --exp <name> --stage eval
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.chdir("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK")


def load_cfg(exp):
    """Import trainYolo's module-level config for `exp`. Importing is deliberate:
    re-declaring the hyperparameters here would let them silently diverge from
    the definition the rest of the project cites."""
    sys.argv = ["trainYolo.py", exp]
    import trainYolo as T
    return T


def verify(path):
    """Checkpoint's epoch if it genuinely loads, else None.

    os.path.exists() is not sufficient here: with failing RAM a checkpoint can
    be the right size and still be garbage. Loading it is the only real test.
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
        print(f"  !! {path.name} CORRUPT ({type(e).__name__}: {e})", flush=True)
        return None


def stage_train(T, run_dir):
    from ultralytics import YOLO
    weights = run_dir / "weights"

    ckpt, ep = None, None
    for name in ("last.pt", "last.pt.bak", "best.pt"):
        p = weights / name
        e = verify(p)
        if e is not None:
            ckpt, ep = p, e
            print(f"  resume point: {name} (epoch {e}, 0-indexed)", flush=True)
            break

    if ckpt is not None:
        if ckpt.name == "last.pt":
            try:
                shutil.copy2(ckpt, weights / "last.pt.bak")
            except Exception as e:
                print(f"  (could not refresh last.pt.bak: {e})", flush=True)
        print(f"  RESUMING at epoch {ep + 2}/{T.TRAINING_EPOCHS}", flush=True)
        model = YOLO(str(ckpt))
        # resume must be the explicit path: resume=True makes ultralytics call
        # get_latest_run(), which globs for the newest last.pt anywhere under
        # runs/ and can silently resume a DIFFERENT experiment.
        model.train(resume=str(ckpt), batch=T.BATCH_SIZE, workers=T.WORKERS,
                    cache=False, save_period=-1, plots=True)
        return 0

    print(f"  FRESH START: {T.MODEL_SIZE}, {T.TRAINING_EPOCHS} epochs, "
          f"batch {T.BATCH_SIZE}, workers {T.WORKERS}, patience {T.PATIENCE}",
          flush=True)
    A = T.AUGMENTATION_PARAMS
    model = YOLO(f"{T.MODEL_SIZE}.pt")
    model.train(
        data=T.DATASET_CONFIG, epochs=T.TRAINING_EPOCHS, imgsz=T.IMAGE_SIZE,
        batch=T.BATCH_SIZE, patience=T.PATIENCE, device=T.DEVICE,
        workers=T.WORKERS, save=True,
        save_period=-1, cache=False,          # <- the only memory deviations
        hsv_h=A["hsv_h"], hsv_s=A["hsv_s"], hsv_v=A["hsv_v"],
        degrees=A["degrees"], translate=A["translate"], scale=A["scale"],
        flipud=A["flipud"], fliplr=A["fliplr"], mosaic=A["mosaic"],
        close_mosaic=10,
        single_cls=T._exp.get("single_cls", False), seed=T._exp.get("seed", 0),
        optimizer="auto", weight_decay=1e-3, warmup_epochs=3,
        warmup_momentum=0.8,
        cls=T.CLS_WEIGHT, box=T.BOX_WEIGHT, val=True, iou=0.6,
        project=T.PROJECT_DIR, name=run_dir.name,
        exist_ok=True,   # reuse the dir on a retry instead of spawning "-2"
        verbose=True,
    )
    return 0


def stage_eval(T, run_dir, exp):
    """Evaluation in its own process, so an ultralytics plotting crash (pandas /
    NumPy2 ABI, which has bitten this box) cannot destroy the result."""
    from ultralytics import YOLO
    best = run_dir / "weights" / "best.pt"
    if verify(best) is None:
        print("!! best.pt missing or corrupt - cannot evaluate", flush=True)
        return 4
    model = YOLO(str(best))
    out = {"experiment": exp, "model": T.MODEL_SIZE, "epochs": T.TRAINING_EPOCHS,
           "batch": T.BATCH_SIZE, "patience": T.PATIENCE}
    for split in ("val", "test"):
        r = model.val(data=T.DATASET_CONFIG, imgsz=T.IMAGE_SIZE, batch=16,
                      device=0, iou=0.6, split=split, verbose=True)
        out[split] = {
            "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
            "precision": float(r.box.mp), "recall": float(r.box.mr),
            "per_class_AP50": {n: float(v) for n, v in
                               zip(r.names.values(), r.box.ap50)},
        }
        print(f"\n{split.upper()}: mAP50 {out[split]['mAP50']:.4f}  "
              f"mAP50-95 {out[split]['mAP50-95']:.4f}", flush=True)
    with open(f"{exp}_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {exp}_results.json", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--stage", choices=("train", "eval"), required=True)
    a = ap.parse_args()
    T = load_cfg(a.exp)
    run_dir = Path(T.PROJECT_DIR) / f"train_{T.MODEL_SIZE}_{a.exp}"
    sys.exit(stage_train(T, run_dir) if a.stage == "train"
             else stage_eval(T, run_dir, a.exp))
