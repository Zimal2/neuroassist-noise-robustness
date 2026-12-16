"""
RE-VALIDATE THE CURRENT BEST MODEL ON THE CLEAN (v2) SPLIT
==========================================================
train_yolov8s-7 reported val P=0.483 R=0.472 mAP50=0.405 - but that was
measured on a val set where 1,394 of 4,123 images were augmented near-copies
of images already in the same split's originals. Those copies differ from
their source by only +-15% amplitude and 3% noise and are downscaled
1280 -> 640 before the model sees them, so they inflate the apparent sample
size without adding information.

This script re-runs the SAME weights against yolo_dataset_v2, whose val/test
contain original windows only. It changes nothing about the model - it just
tells you what the honest number actually is, so every future experiment has
a comparable baseline.

Expect mAP50 to come in below 0.405. That drop is the inflation coming out,
not a regression.

Run:  python revalidate_baseline.py
Takes ~2-3 min. No training, no GPU memory pressure.
"""

import os
import pickle

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not found! pip install ultralytics")
    exit(1)

# =========================
# CONFIGURATION
# =========================

# The current best run. imgsz MUST match what these weights were trained at
# (640) - validating a 640-trained model at 800 measures a resolution shift,
# not the model.
BASELINE_WEIGHTS = ("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/"
                    "eeg_yolo_runs/train_yolov8s-7/weights/best.pt")
BASELINE_IMGSZ = 640

OLD_DATA = "yolo_dataset/data.yaml"      # aug copies present in val/test
NEW_DATA = "yolo_dataset_v2/data.yaml"   # originals only in val/test

BATCH = 16
DEVICE = 0
IOU = 0.6

# Compare against the old dataset too, so the difference is measured rather
# than assumed. Set False to skip (halves the runtime).
ALSO_RUN_OLD = True


def summarize(res):
    """Pull the headline metrics out of an Ultralytics DetMetrics object."""
    box = res.box
    return {
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "P": float(box.mp),
        "R": float(box.mr),
    }


def run(data_yaml, split, tag):
    if not os.path.exists(data_yaml):
        print(f"  SKIP {tag}: {data_yaml} not found "
              f"(run datasetPrep.py first)")
        return None
    print(f"\n>>> {tag}  [{data_yaml} :: {split}]")
    model = YOLO(BASELINE_WEIGHTS)
    res = model.val(
        data=data_yaml,
        split=split,
        imgsz=BASELINE_IMGSZ,
        batch=BATCH,
        device=DEVICE,
        iou=IOU,
        verbose=False,
    )
    m = summarize(res)
    # Per-class AP50, so you can see which classes the aug copies were
    # propping up.
    per_class = {}
    try:
        names = res.names
        for i, c in enumerate(res.box.ap_class_index):
            per_class[names[int(c)]] = float(res.box.ap50[i])
    except Exception:
        pass
    return m, per_class


def main():
    if not os.path.exists(BASELINE_WEIGHTS):
        print(f"Baseline weights not found: {BASELINE_WEIGHTS}")
        exit(1)

    print("=" * 78)
    print("BASELINE RE-VALIDATION - same weights, clean vs inflated eval set")
    print("=" * 78)
    print(f"weights : {BASELINE_WEIGHTS}")
    print(f"imgsz   : {BASELINE_IMGSZ} (matches training)")

    rows = []
    for data_yaml, label in ([(OLD_DATA, "OLD (aug in val/test)")]
                             if ALSO_RUN_OLD else []) + [
            (NEW_DATA, "NEW (originals only)")]:
        for split in ("val", "test"):
            out = run(data_yaml, split, f"{label} / {split}")
            if out:
                m, pc = out
                rows.append((label, split, m, pc))

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"{'dataset':<26} {'split':<6} {'P':>7} {'R':>7} "
          f"{'mAP50':>8} {'mAP50-95':>9}")
    print("-" * 78)
    for label, split, m, _ in rows:
        print(f"{label:<26} {split:<6} {m['P']:>7.3f} {m['R']:>7.3f} "
              f"{m['mAP50']:>8.3f} {m['mAP50-95']:>9.3f}")

    print("\nPER-CLASS AP50")
    print("-" * 78)
    for label, split, _, pc in rows:
        if not pc:
            continue
        print(f"\n{label} / {split}:")
        for name, ap in sorted(pc.items(), key=lambda x: -x[1]):
            print(f"    {name:<26} {ap:.3f}")

    print("\n" + "=" * 78)
    print("Use the NEW/val row as the baseline every future experiment is\n"
          "compared against. Report NEW/test only once, at the end.")
    print("=" * 78)


if __name__ == "__main__":
    main()
