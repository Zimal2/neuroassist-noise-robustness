"""
CONFIDENCE-THRESHOLD SWEEP - 4-SECOND 3-CLASS CORPUS
====================================================
The 5-fold numbers were all computed at a fixed conf=0.25, which was never
tuned. The result is lopsided: precision 0.890 but recall 0.674 at window level,
i.e. the model stays silent on detections it is 15-20% sure about, and a good
share of those are real. mAP is threshold-free, but every F1 / sensitivity /
specificity figure we report is not.

METHOD
------
Run inference ONCE per fold at conf=0.001 and cache every box with its score.
Thresholding is then pure arithmetic, so the whole sweep costs one inference
pass instead of one pass per threshold.

Reports, for each threshold:
  * detection-level P / R / F1 at temporal IoU 0.3 (the framing justified by the
    sub-second anchor jitter - see PROJECT_NOTES.md section 6.1)
  * window-level screening sensitivity / specificity / precision / F1
and prints the F1-optimal threshold for each, plus a precision-recall table so
an operating point can be chosen deliberately rather than inherited.

Usage:
    python3 conf_sweep_4s.py --folds 4          # one fold, ~40 min
    python3 conf_sweep_4s.py                    # all five, ~3.5 h
    python3 conf_sweep_4s.py --from-cache       # re-sweep, no GPU
"""

import argparse
import collections
import glob
import json
import os
import pickle

import numpy as np

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
WEIGHTS = RUNS + "/train_yolov8s_merged4s_cv%d/weights/best.pt"
DSET = "yolo_dataset_merged4s_clean_fold%d"
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]

# Inference floor. Must be <= the lowest swept threshold and no lower: at 0.001
# NMS has to sort thousands of near-zero boxes per image, which ran ~3x slower
# AND tripped "NMS time limit exceeded", where NMS bails early and returns
# incompletely filtered detections - a correctness problem, not just a speed one.
INFER_CONF = 0.02
IOU_NMS = 0.6
BATCH = 64
MAX_DET = 300               # Ultralytics default, stated explicitly
CACHE = "conf_sweep_cache_fold%d.pkl"
OUT_JSON = "conf_sweep_4s_results.json"

THRESHOLDS = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30,
              0.35, 0.40, 0.50, 0.60, 0.70]


def temporal_iou(a, b):
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(stub, lbl_dir):
    p = os.path.join(lbl_dir, stub + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as fh:
        for line in fh:
            t = line.split()
            if len(t) != 5:
                continue
            c = int(t[0])
            xc, yc, w, h = [float(x) for x in t[1:]]
            out.append((c, (xc - w/2, yc - h/2, xc + w/2, yc + h/2)))
    return out


def infer_fold(k):
    """Cache (preds_with_scores, gts) for one fold."""
    cpath = CACHE % k
    if os.path.exists(cpath):
        print("fold %d: using cache %s" % (k, cpath))
        with open(cpath, "rb") as fh:
            return pickle.load(fh)

    from ultralytics import YOLO
    wpath = WEIGHTS % k
    img_dir = os.path.join(DSET % k, "images", "test")
    lbl_dir = os.path.join(DSET % k, "labels", "test")
    if not os.path.exists(wpath):
        print("  ! no weights for fold %d" % k)
        return None

    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    print("fold %d: %d test images, inferring at conf=%.3f"
          % (k, len(paths), INFER_CONF), flush=True)

    model = YOLO(wpath)
    preds, gts = {}, {}
    for i in range(0, len(paths), BATCH):
        chunk = paths[i:i + BATCH]
        res = model.predict(source=chunk, save=False, conf=INFER_CONF,
                            iou=IOU_NMS, max_det=MAX_DET,
                            verbose=False, device=0)
        for pth, r in zip(chunk, res):
            stub = os.path.basename(pth)[:-4]
            pl = []
            for b in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxyn[0]]
                pl.append((int(b.cls[0]), float(b.conf[0]), (x1, y1, x2, y2)))
            preds[stub] = pl
            gts[stub] = load_gt(stub, lbl_dir)
        if (i // BATCH) % 100 == 0:
            print("   %6d/%d" % (i, len(paths)), flush=True)

    data = (preds, gts)
    with open(cpath, "wb") as fh:
        pickle.dump(data, fh)
    print("fold %d: cached -> %s" % (k, cpath))
    return data


def score_at(preds, gts, thr):
    """Detection-level (temporal IoU 0.3, class-aware) + window-level."""
    tp = n_pred = n_gt = 0
    hit = collections.Counter()
    gtc = collections.Counter()
    wtp = wfp = wfn = wtn = 0

    for stub, gl in gts.items():
        pl = [p for p in preds.get(stub, []) if p[1] >= thr]
        n_pred += len(pl)
        n_gt += len(gl)
        for c, _ in gl:
            gtc[c] += 1

        used = [False] * len(pl)
        for gc, gb in gl:
            best_j, best_v = -1, 0.0
            for j, (pc, _s, pb) in enumerate(pl):
                if used[j] or pc != gc:
                    continue
                v = temporal_iou(pb, gb)
                if v >= 0.3 and v > best_v:
                    best_v, best_j = v, j
            if best_j >= 0:
                used[best_j] = True
                tp += 1
                hit[gc] += 1

        g_has, p_has = len(gl) > 0, len(pl) > 0
        if g_has and p_has:
            wtp += 1
        elif g_has:
            wfn += 1
        elif p_has:
            wfp += 1
        else:
            wtn += 1

    P = tp / n_pred if n_pred else 0.0
    R = tp / n_gt if n_gt else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    sens = wtp / (wtp + wfn) if (wtp + wfn) else 0.0
    spec = wtn / (wtn + wfp) if (wtn + wfp) else 0.0
    wprec = wtp / (wtp + wfp) if (wtp + wfp) else 0.0
    wF = 2 * wprec * sens / (wprec + sens) if (wprec + sens) else 0.0
    return {"P": P, "R": R, "F1": F, "n_pred": n_pred, "n_gt": n_gt,
            "w_sens": sens, "w_spec": spec, "w_prec": wprec, "w_F1": wF,
            "w_bal_acc": (sens + spec) / 2,
            "per_class_recall": {NAMES[c]: (hit[c] / gtc[c] if gtc[c] else 0.0)
                                 for c in sorted(gtc)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--from-cache", action="store_true",
                    help="sweep only folds already cached; no GPU needed")
    args = ap.parse_args()

    per_fold = {}
    for k in args.folds:
        if args.from_cache and not os.path.exists(CACHE % k):
            continue
        d = infer_fold(k)
        if d is None:
            continue
        preds, gts = d
        per_fold[k] = {t: score_at(preds, gts, t) for t in THRESHOLDS}
        json.dump({str(a): {str(b): c for b, c in v.items()}
                   for a, v in per_fold.items()}, open(OUT_JSON, "w"), indent=1)

    if not per_fold:
        print("nothing to sweep")
        return

    folds = sorted(per_fold)
    print("\n" + "=" * 84)
    print("CONFIDENCE SWEEP - mean over folds %s" % folds)
    print("=" * 84)
    print("%6s | %-26s | %-32s" % ("", "DETECTION (temporal IoU 0.3)",
                                   "WINDOW-LEVEL SCREENING"))
    print("%6s | %7s %7s %7s | %7s %7s %7s %7s" %
          ("conf", "P", "R", "F1", "sens", "spec", "prec", "F1"))
    print("-" * 84)

    def m(t, key):
        return float(np.mean([per_fold[k][t][key] for k in folds]))

    for t in THRESHOLDS:
        star = ""
        print("%6.2f | %7.3f %7.3f %7.3f | %7.3f %7.3f %7.3f %7.3f%s" %
              (t, m(t, "P"), m(t, "R"), m(t, "F1"),
               m(t, "w_sens"), m(t, "w_spec"), m(t, "w_prec"), m(t, "w_F1"), star))

    best_det = max(THRESHOLDS, key=lambda t: m(t, "F1"))
    best_win = max(THRESHOLDS, key=lambda t: m(t, "w_F1"))
    print("-" * 84)
    print("BEST detection F1   : conf %.2f  ->  F1 %.3f  (P %.3f / R %.3f)"
          % (best_det, m(best_det, "F1"), m(best_det, "P"), m(best_det, "R")))
    print("BEST window-level F1: conf %.2f  ->  F1 %.3f  (sens %.3f / spec %.3f)"
          % (best_win, m(best_win, "w_F1"), m(best_win, "w_sens"), m(best_win, "w_spec")))
    print("\nBaseline for comparison, conf 0.25:  detection F1 %.3f, window F1 %.3f"
          % (m(0.25, "F1"), m(0.25, "w_F1")))

    print("\nPER-CLASS RECALL at the detection-optimal threshold (%.2f):" % best_det)
    for c in NAMES:
        vals = [per_fold[k][best_det]["per_class_recall"].get(c) for k in folds]
        vals = [v for v in vals if v is not None]
        if vals:
            print("   %-14s %.3f" % (c, float(np.mean(vals))))

    print("\nwrote %s" % OUT_JSON)
    print("caches kept (conf_sweep_cache_fold*.pkl) - re-sweep with --from-cache, no GPU")


if __name__ == "__main__":
    main()
