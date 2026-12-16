"""
AGGREGATE THE MERGED-CORPUS 5-FOLD CV
=====================================
Same reporting as aggregate_cv.py, pointed at the merged runs:

  - per-fold P / R / mAP50 / mAP50-95 on each fold's OWN held-out test split
  - per-class AP50 as mean +- std across the folds where the class is present,
    alongside the number of RECORDINGS that carry it (which is what the
    per-class score actually tracks)
  - window-level screening (sensitivity / specificity / PPV) pooled over folds
  - a side-by-side against the pre-merge run in cv_results.json

Classes absent from a fold's test split are excluded from that fold's mean
rather than counted as zero. On this corpus every class is present in all five
folds, unlike the pre-merge split where Polyspike appeared in only three.

Usage:  python3 aggregate_merged_cv.py
"""

import os
import gc
import sys
import glob
import json
import numpy as np
from collections import Counter, defaultdict

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not found! pip install ultralytics")
    sys.exit(1)

PROJECT_DIR = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
N_FOLDS = 5
IMGSZ = 640
BATCH = 32
IOU_NMS = 0.6
CONF_SCREEN = 0.35          # same operating point as inference2.py

OUT_JSON = "merged_cv_results.json"
PARTIAL = "merged_cv_partial.json"     # per-fold cache; makes this resumable
PRE_MERGE = "cv_results.json"

# Screening is the secondary metric and the only part that has ever crashed.
# Run with --no-screen to get the detection table fast and reliably.
SKIP_SCREEN = "--no-screen" in sys.argv


def fold_weights(k):
    """Newest best.pt for this fold.

    Ultralytics auto-increments the run folder, so a fold that was started and
    aborted leaves train_yolov8s_merged_cv{k}, ...-2, ...-3 behind and the real
    run lands in the highest suffix. Assuming the bare name silently scored a
    stale model for fold 1 and skipped fold 0 entirely (its bare folder has no
    weights at all), so resolve by modification time instead.
    """
    cands = glob.glob(os.path.join(PROJECT_DIR,
                                   f"train_yolov8s_merged_cv{k}", "weights", "best.pt"))
    cands += glob.glob(os.path.join(PROJECT_DIR,
                                    f"train_yolov8s_merged_cv{k}-*", "weights", "best.pt"))
    if not cands:
        return None
    return max(cands, key=os.path.getmtime)


def fold_paths(k):
    return (fold_weights(k),
            f"yolo_dataset_merged_fold{k}/data.yaml",
            f"yolo_dataset_merged_fold{k}/images/test",
            f"yolo_dataset_merged_fold{k}/labels/test")


def gt_counts(label_dir, id2name):
    """Ground-truth boxes and distinct RECORDINGS per class in a split."""
    boxes = Counter()
    recs = defaultdict(set)
    for p in glob.glob(os.path.join(label_dir, "*.txt")):
        rec = os.path.basename(p)[:-4].split("_w")[0]
        for line in open(p):
            q = line.split()
            if len(q) == 5:
                n = id2name.get(int(q[0]), "class%s" % q[0])
                boxes[n] += 1
                recs[n].add(rec)
    return boxes, {k: len(v) for k, v in recs.items()}


def main():
    with open("eeg_data/merged_annotations.json") as fh:
        cm = json.load(fh)["class_map"]
    id2name = {v: k for k, v in cm.items()}
    classes = sorted(cm, key=lambda k: cm[k])

    # ---- resume from the per-fold cache -----------------------------------
    # The first attempt died silently inside fold 3's screening loop (an OOM
    # kill leaves no traceback) and lost four folds of finished GPU work. Each
    # fold is now written to disk the moment it completes.
    cache = {}
    if os.path.exists(PARTIAL):
        with open(PARTIAL) as fh:
            cache = json.load(fh)
        print("resuming: %d fold(s) already scored (%s)"
              % (len(cache), ", ".join(sorted(cache))))

    per_fold = []
    per_class_ap = defaultdict(list)
    per_class_boxes = defaultdict(list)
    per_class_recs = defaultdict(list)
    screen = Counter()

    for k in range(N_FOLDS):
        if str(k) in cache:
            c = cache[str(k)]
            per_fold.append(c["metrics"])
            for cls, v in c["per_class"].items():
                per_class_ap[cls].append(v["ap50"])
                per_class_boxes[cls].append(v["boxes"])
                per_class_recs[cls].append(v["recs"])
            screen.update(c["screen"])
            print("fold %d: from cache (mAP50 %.3f)" % (k, c["metrics"]["mAP50"]))
            continue

        w, data, img_dir, lbl_dir = fold_paths(k)
        if w is None or not os.path.exists(w):
            print("fold %d: no best.pt found - skipping (did this fold train?)" % k)
            continue
        print("fold %d weights: %s" % (k, w))
        if not os.path.isdir(lbl_dir):
            print("fold %d: %s missing - rebuild with "
                  "python3 prep_merged_fold.py --fold %d" % (k, lbl_dir, k))
            continue

        boxes, recs = gt_counts(lbl_dir, id2name)
        print("\n%s\nFOLD %d  (%d test boxes over %d images)\n%s"
              % ("=" * 78, k, sum(boxes.values()),
                 len(glob.glob(os.path.join(img_dir, "*.jpg"))), "=" * 78))

        model = YOLO(w)
        r = model.val(data=data, split="test", imgsz=IMGSZ, batch=BATCH,
                      device=0, iou=IOU_NMS, verbose=False, plots=False)

        fold_metrics = {"fold": k, "P": float(r.box.mp), "R": float(r.box.mr),
                        "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map)}
        per_fold.append(fold_metrics)
        fold_cls = {}
        print("  P %.3f  R %.3f  mAP50 %.3f  mAP50-95 %.3f"
              % (r.box.mp, r.box.mr, r.box.map50, r.box.map))

        got = {}
        for pos, cid in enumerate(r.box.ap_class_index):
            got[id2name.get(int(cid), "class%d" % cid)] = float(r.box.ap50[pos])

        for c in classes:
            if boxes.get(c, 0) == 0:
                print("    %-24s ABSENT from this fold's test set - excluded" % c)
                continue
            v = got.get(c)
            if v is None:
                continue
            per_class_ap[c].append(v)
            per_class_boxes[c].append(boxes[c])
            per_class_recs[c].append(recs.get(c, 0))
            fold_cls[c] = {"ap50": v, "boxes": boxes[c], "recs": recs.get(c, 0)}
            print("    %-24s AP50 %.3f   (%d boxes, %d recordings)"
                  % (c, v, boxes[c], recs.get(c, 0)))

        # Cache the detection metrics BEFORE screening. Screening has now killed
        # this script twice with no traceback (SIGKILL / OOM), each time
        # discarding finished GPU work. Detection metrics are the headline; the
        # screening confusion counts are secondary and must never take them down.
        cache[str(k)] = {"metrics": fold_metrics, "per_class": fold_cls,
                         "screen": {}, "weights": w}
        with open(PARTIAL, "w") as fh:
            json.dump(cache, fh, indent=1)
        print("  cached fold %d detection metrics -> %s" % (k, PARTIAL))

        # ---- window-level screening, pooled over folds ----
        if not SKIP_SCREEN:
            fold_screen = Counter()
            paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
            try:
                for s in range(0, len(paths), 256):
                    chunk = paths[s:s + 256]
                    for p, rr in zip(chunk, model.predict(
                            source=chunk, save=False, conf=CONF_SCREEN,
                            iou=IOU_NMS, stream=True, verbose=False)):
                        has_pred = rr.boxes is not None and len(rr.boxes) > 0
                        lp = os.path.join(
                            lbl_dir, os.path.splitext(os.path.basename(p))[0] + ".txt")
                        has_gt = os.path.exists(lp) and os.path.getsize(lp) > 0
                        fold_screen["TP" if (has_pred and has_gt) else
                                    "FP" if (has_pred and not has_gt) else
                                    "FN" if (not has_pred and has_gt) else "TN"] += 1
                        del rr
                    gc.collect()
                screen.update(fold_screen)
                cache[str(k)]["screen"] = dict(fold_screen)
                with open(PARTIAL, "w") as fh:
                    json.dump(cache, fh, indent=1)
            except Exception as e:
                print("  screening failed for fold %d (%r) - detection metrics kept"
                      % (k, e))
        del model
        gc.collect()

    if not per_fold:
        print("\nNo folds found. Run ./run_merged_cv.sh first.")
        return

    def ms(key):
        v = [f[key] for f in per_fold]
        return float(np.mean(v)), float(np.std(v))

    print("\n" + "=" * 78)
    print("MERGED CORPUS  -  RECORDING-WISE %d-FOLD CV  (%d folds scored)"
          % (N_FOLDS, len(per_fold)))
    print("=" * 78)
    for key in ("P", "R", "mAP50", "mAP50_95"):
        m, s = ms(key)
        print("  %-10s %.3f +- %.3f" % (key, m, s))

    print("\n  %-24s %16s %10s %12s" % ("class", "AP50 (mean+-std)", "folds", "recs/fold"))
    per_class_summary = {}
    for c in classes:
        v = per_class_ap.get(c, [])
        if not v:
            print("  %-24s %16s" % (c, "absent everywhere"))
            continue
        m, s = float(np.mean(v)), float(np.std(v))
        rr = float(np.mean(per_class_recs[c]))
        per_class_summary[c] = {"ap50_mean": m, "ap50_std": s, "n_folds": len(v),
                                "mean_test_recordings": rr,
                                "ap50_per_fold": v}
        print("  %-24s %8.3f +- %.3f %10d %12.0f" % (c, m, s, len(v), rr))

    tp, fp, fn, tn = (screen["TP"], screen["FP"], screen["FN"], screen["TN"])
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    print("\n  window-level screening @ conf %.2f (pooled over folds)" % CONF_SCREEN)
    print("    TP %d  FP %d  FN %d  TN %d" % (tp, fp, fn, tn))
    print("    sensitivity %.3f   specificity %.3f   PPV %.3f" % (sens, spec, ppv))

    # ---- comparison against the pre-merge run ----
    if os.path.exists(PRE_MERGE):
        with open(PRE_MERGE) as fh:
            old = json.load(fh)
        om = float(np.mean([f["mAP50"] for f in old["per_fold"]]))
        os_ = float(np.std([f["mAP50"] for f in old["per_fold"]]))
        nm, ns = ms("mAP50")
        print("\n" + "=" * 78)
        print("BEFORE / AFTER  (both recording-wise CV, so directly comparable)")
        print("=" * 78)
        print("  %-24s %18s %18s" % ("", "pre-merge", "merged"))
        print("  %-24s %10.3f +- %.3f %10.3f +- %.3f"
              % ("mAP50", om, os_, nm, ns))
        for c in classes:
            o = old["per_class_ap50"].get(c, [])
            n = per_class_ap.get(c, [])
            if not n:
                continue
            om_ = float(np.mean(o)) if o else float("nan")
            print("  %-24s %10.3f (%d folds) %10.3f (%d folds)"
                  % (c, om_, len(o), float(np.mean(n)), len(n)))
        s_old = old.get("screening", {})
        if s_old:
            o_sens = s_old["TP"] / (s_old["TP"] + s_old["FN"])
            o_spec = s_old["TN"] / (s_old["TN"] + s_old["FP"])
            o_ppv = s_old["TP"] / (s_old["TP"] + s_old["FP"])
            print("  %-24s %10.3f %18.3f" % ("sensitivity", o_sens, sens))
            print("  %-24s %10.3f %18.3f" % ("specificity", o_spec, spec))
            print("  %-24s %10.3f %18.3f" % ("PPV", o_ppv, ppv))

    with open(OUT_JSON, "w") as fh:
        json.dump({"per_fold": per_fold,
                   "per_class": per_class_summary,
                   "per_class_ap50": {k: v for k, v in per_class_ap.items()},
                   "screening": dict(screen),
                   "conf_screen": CONF_SCREEN}, fh, indent=1)
    print("\nwrote %s" % OUT_JSON)


if __name__ == "__main__":
    main()
