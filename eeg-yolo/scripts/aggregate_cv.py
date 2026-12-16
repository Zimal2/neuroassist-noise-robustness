"""
AGGREGATE PATIENT-WISE CROSS-VALIDATION RESULTS
===============================================
Scores each of the 5 patient-wise folds on ITS OWN test split and reports
mean +- std, which is the number to publish.

WHY MEAN +- STD AND NOT A SINGLE NUMBER
---------------------------------------
The rare classes live in very few recordings (Polyspike in 3, Sharp Wave in 11).
Under a patient-wise split any single test set therefore rests on one or two
recordings for those classes, so one split's number is mostly luck. Across 5
folds every recording is tested exactly once, and the spread across folds tells
you how much of the score is real.

CLASS-AWARE AGGREGATION (the part that is easy to get wrong)
-----------------------------------------------------------
A class that is ABSENT from a fold's test split has no AP for that fold -
Ultralytics reports 0.0, which is not the same thing. Averaging those zeros in
would silently understate every rare class. So each class is averaged ONLY over
the folds where it actually has test instances, and the number of contributing
folds is printed next to it. A class backed by too few folds is flagged rather
than quietly reported.

Also reports:
  - the 4-class mean (excluding Polyspike), the project's headline metric
  - window-level screening (sensitivity / specificity) pooled over all folds,
    which is the framing used for clinical screening tools

Usage:  python aggregate_cv.py
"""

import os
import sys
import glob
import json
import pickle
from collections import Counter, defaultdict

import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not found! pip install ultralytics")
    sys.exit(1)

PROJECT_DIR = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
N_FOLDS = 5
IMGSZ = 640
BATCH = 16
IOU_NMS = 0.6
CONF_SCREEN = 0.35      # matches inference2.py's tuned operating point

# Excluded from the headline mean: 115 boxes across 3 recordings is too few to
# estimate reliably. Reported separately, never hidden.
RARE_EXCLUDED = "Polyspike"

OUT_JSON = "cv_results.json"


def fold_paths(k):
    return (os.path.join(PROJECT_DIR, f"train_yolov8s_patient_cv{k}",
                         "weights", "best.pt"),
            f"yolo_dataset_v7_fold{k}/data.yaml",
            f"yolo_dataset_v7_fold{k}/images/test",
            f"yolo_dataset_v7_fold{k}/labels/test")


def gt_counts(label_dir, id2name):
    """Ground-truth box count per class in a split, read from the label files
    rather than from Ultralytics, so 'absent' is distinguishable from 'zero'."""
    c = Counter()
    for p in glob.glob(os.path.join(label_dir, "*.txt")):
        for line in open(p):
            q = line.split()
            if len(q) == 5:
                c[id2name.get(int(q[0]), f"class{q[0]}")] += 1
    return c


def main():
    with open("eeg_data/class_mapping.pkl", "rb") as f:
        cm = pickle.load(f)
    id2name = {v: k for k, v in cm.items()}
    classes = sorted(cm, key=lambda k: cm[k])

    per_fold = []          # overall metrics
    per_class_ap = defaultdict(list)   # class -> [ap50 in folds where present]
    per_class_folds = Counter()
    screen = Counter()     # pooled window-level confusion counts

    for k in range(N_FOLDS):
        w, data, img_dir, lbl_dir = fold_paths(k)
        if not os.path.exists(w):
            print(f"fold {k}: {w} not found - skipping (did this fold train?)")
            continue

        present = gt_counts(lbl_dir, id2name)
        print(f"\n{'='*78}\nFOLD {k}  ({sum(present.values())} test boxes)\n{'='*78}")

        model = YOLO(w)
        r = model.val(data=data, split="test", imgsz=IMGSZ, batch=BATCH,
                      device=0, iou=IOU_NMS, verbose=False, plots=False)

        per_fold.append({
            "fold": k,
            "P": float(r.box.mp), "R": float(r.box.mr),
            "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
        })
        print(f"  P {r.box.mp:.3f}  R {r.box.mr:.3f}  "
              f"mAP50 {r.box.map50:.3f}  mAP50-95 {r.box.map:.3f}")

        # ---- per-class AP50, only for classes actually present in this test ----
        ap50 = r.box.ap50
        idxs = r.box.ap_class_index
        got = {}
        for pos, cid in enumerate(idxs):
            got[id2name.get(int(cid), f"class{cid}")] = float(ap50[pos])

        for c in classes:
            if present.get(c, 0) == 0:
                print(f"    {c:<24} ABSENT from this fold's test set - excluded")
                continue
            v = got.get(c)
            if v is None:
                continue
            per_class_ap[c].append(v)
            per_class_folds[c] += 1
            print(f"    {c:<24} AP50 {v:.3f}   ({present[c]} boxes)")

        # ---- window-level screening, pooled ----
        paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        for s in range(0, len(paths), 64):
            chunk = paths[s:s + 64]
            res = model.predict(source=chunk, save=False, conf=CONF_SCREEN,
                                iou=IOU_NMS, verbose=False)
            for p, rr in zip(chunk, res):
                has_pred = rr.boxes is not None and len(rr.boxes) > 0
                lp = os.path.join(lbl_dir,
                                  os.path.splitext(os.path.basename(p))[0] + ".txt")
                has_gt = os.path.exists(lp) and os.path.getsize(lp) > 0
                screen["TP" if (has_pred and has_gt) else
                       "FP" if (has_pred and not has_gt) else
                       "FN" if (not has_pred and has_gt) else "TN"] += 1

    if not per_fold:
        print("\nNo folds found. Run ./run_cv.sh first.")
        return

    # =========================
    # AGGREGATE
    # =========================
    def ms(key):
        v = np.array([f[key] for f in per_fold])
        return v.mean(), v.std()

    print("\n" + "=" * 78)
    print(f"PATIENT-WISE {len(per_fold)}-FOLD CROSS-VALIDATION  (mean +- std)")
    print("=" * 78)
    for key, label in [("P", "Precision"), ("R", "Recall"),
                       ("mAP50", "mAP50"), ("mAP50_95", "mAP50-95")]:
        m, s = ms(key)
        print(f"  {label:<12} {m:.3f} +- {s:.3f}   "
              f"(folds: {', '.join(f'{f[key]:.3f}' for f in per_fold)})")

    print("\n" + "-" * 78)
    print(f"{'class':<24}{'AP50 mean':>11}{'std':>9}{'folds':>8}")
    print("-" * 78)
    means = {}
    for c in classes:
        vals = per_class_ap.get(c, [])
        if not vals:
            print(f"{c:<24}{'n/a':>11}{'-':>9}{0:>8}   never in a test split")
            continue
        m, s = float(np.mean(vals)), float(np.std(vals))
        means[c] = m
        # Polyspike lives in 3 recordings, so it can only ever reach 3 of the 5
        # test folds. 3 or fewer contributing folds is not a reportable estimate.
        flag = "   <-- too few folds, do not report alone" if len(vals) <= 3 else ""
        print(f"{c:<24}{m:>11.3f}{s:>9.3f}{len(vals):>8}{flag}")

    four = [m for c, m in means.items() if c != RARE_EXCLUDED]
    if four:
        print("-" * 78)
        print(f"{'4-class mean (excl. ' + RARE_EXCLUDED + ')':<24}"
              f"{np.mean(four):>11.3f}")

    # ---- window-level screening ----
    tp, fp, fn, tn = screen["TP"], screen["FP"], screen["FN"], screen["TN"]
    sens = tp / (tp + fn) if (tp + fn) else 0
    spec = tn / (tn + fp) if (tn + fp) else 0
    ppv = tp / (tp + fp) if (tp + fp) else 0
    f1 = 2 * ppv * sens / (ppv + sens) if (ppv + sens) else 0
    print("\n" + "=" * 78)
    print(f"WINDOW-LEVEL SCREENING, pooled over folds (conf={CONF_SCREEN})")
    print("=" * 78)
    print(f"  TP {tp}  FP {fp}  FN {fn}  TN {tn}")
    print(f"  Sensitivity {sens:.3f}   Specificity {spec:.3f}   "
          f"PPV {ppv:.3f}   F1 {f1:.3f}")
    print(f"  Balanced accuracy {(sens + spec) / 2:.3f}")

    with open(OUT_JSON, "w") as f:
        json.dump({
            "per_fold": per_fold,
            "per_class_ap50": {c: per_class_ap[c] for c in per_class_ap},
            "screening": dict(screen),
        }, f, indent=2)
    print(f"\nSaved raw numbers to {OUT_JSON}")

    print("\n" + "=" * 78)
    print("Report these ALONGSIDE the window-level-split numbers, and state the")
    print("split protocol explicitly. They answer different questions.")
    print("=" * 78)


if __name__ == "__main__":
    main()
