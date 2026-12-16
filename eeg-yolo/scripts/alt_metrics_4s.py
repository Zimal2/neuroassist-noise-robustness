"""
ALTERNATIVE EVALUATION FRAMINGS - 4-SECOND 3-CLASS CORPUS, ALL 5 FOLDS
======================================================================
Rebuild of alternative_metrics.py for the 2026-08 corpus. The original is
hardwired to yolo_dataset_v6/ and a pickled class map, both of which are gone.

WHY THIS IS NOT METRIC SHOPPING
-------------------------------
Every framing below is computed and printed together, and the strict number is
always shown first. The justification for looking past strict 2-D IoU is
measured, not rhetorical:

  * 98% of the annotation CSVs (1,165/1,189) record `File Start` only to the
    whole second while the events themselves carry milliseconds. Every
    recording therefore carries an unknown constant time offset in [0, 1) s,
    and at a 4 s window 1 s is 25% of the image width.
  * With a median event of 1.7 s, a PERFECT detector passes temporal IoU 0.5
    only when that offset is <= 0.57 s - about 57% of the time. For 1.0 s
    events (Sharp Wave) it is <= 0.33 s, about 33%.
  * The vertical extent of a box is which channels the annotator named, and
    60% of boxes span 87% of the image height. Scoring on it measures a
    rendering choice.

So strict IoU 0.5 is partly measuring the annotation format. Report it, but
report what the model can actually be held responsible for alongside it.

Usage:
    python3 alt_metrics_4s.py                 # all folds
    python3 alt_metrics_4s.py --folds 4       # one fold
    python3 alt_metrics_4s.py --limit 4000    # quick smoke test
"""

import argparse
import collections
import glob
import json
import os

import numpy as np

from ultralytics import YOLO

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
WEIGHTS = RUNS + "/train_yolov8s_merged4s_cv%d/weights/best.pt"
DSET = "yolo_dataset_merged4s_clean_fold%d"
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]

CONF = 0.25
IOU_NMS = 0.6
BATCH = 64
OUT_JSON = "alt_metrics_4s_results.json"


# ------------------------------------------------------------------ geometry
def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def temporal_iou(a, b):
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    union = (a[2]-a[0]) + (b[2]-b[0]) - inter
    return inter / union if union > 0 else 0.0


def greedy_match(preds, gts, ok):
    """Greedy 1:1. preds/gts are (label, xyxy). ok(pbox,gbox,plab,glab)->score."""
    used = [False] * len(preds)
    tp = 0
    hit_by_cls = collections.Counter()
    for gl, gb in gts:
        best_j, best_v = -1, 0.0
        for j, (pl, pb) in enumerate(preds):
            if used[j]:
                continue
            v = ok(pb, gb, pl, gl)
            if v > best_v:
                best_v, best_j = v, j
        if best_j >= 0:
            used[best_j] = True
            tp += 1
            hit_by_cls[gl] += 1
    return tp, hit_by_cls


def prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


# --------------------------------------------------------------- one fold
def load_gt(stub, lbl_dir):
    """YOLO label file -> [(cls, xyxy)] in normalized coords."""
    p = os.path.join(lbl_dir, stub + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as fh:
        for line in fh:
            t = line.split()
            if len(t) != 5:
                continue
            c, xc, yc, w, h = int(t[0]), *[float(x) for x in t[1:]]
            out.append((c, (xc - w/2, yc - h/2, xc + w/2, yc + h/2)))
    return out


def run_fold(k, limit=0):
    wpath = WEIGHTS % k
    img_dir = os.path.join(DSET % k, "images", "test")
    lbl_dir = os.path.join(DSET % k, "labels", "test")
    if not os.path.exists(wpath):
        print("  ! no weights for fold %d (%s)" % (k, wpath))
        return None

    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if limit:
        paths = paths[:limit]
    print("fold %d: %d test images" % (k, len(paths)))

    model = YOLO(wpath)
    preds_of, gts_of = {}, {}
    for i in range(0, len(paths), BATCH):
        chunk = paths[i:i + BATCH]
        res = model.predict(source=chunk, save=False, conf=CONF, iou=IOU_NMS,
                            verbose=False, device=0)
        for pth, r in zip(chunk, res):
            stub = os.path.basename(pth)[:-4]
            pl = []
            for b in r.boxes:
                x1, y1, x2, y2 = [float(v) for v in b.xyxyn[0]]
                pl.append((int(b.cls[0]), (x1, y1, x2, y2)))
            preds_of[stub] = pl
            gts_of[stub] = load_gt(stub, lbl_dir)
        if (i // BATCH) % 50 == 0:
            print("   %6d/%d" % (i, len(paths)), flush=True)

    same = lambda a, b: a == b

    FRAMINGS = [
        ("1. STRICT     class-aware 2-D IoU>=0.5",
         lambda pb, gb, pl, gl: box_iou(pb, gb) if same(pl, gl) and box_iou(pb, gb) >= 0.5 else 0.0),
        ("2. TEMPORAL   class-aware, time IoU>=0.5",
         lambda pb, gb, pl, gl: temporal_iou(pb, gb) if same(pl, gl) and temporal_iou(pb, gb) >= 0.5 else 0.0),
        ("3. TEMPORAL   class-aware, time IoU>=0.3",
         lambda pb, gb, pl, gl: temporal_iou(pb, gb) if same(pl, gl) and temporal_iou(pb, gb) >= 0.3 else 0.0),
        ("4. ANY-OVERLAP class-aware, touches at all",
         lambda pb, gb, pl, gl: 1.0 if same(pl, gl) and temporal_iou(pb, gb) > 0 else 0.0),
        ("5. CLASS-AGNOSTIC 2-D IoU>=0.5",
         lambda pb, gb, pl, gl: box_iou(pb, gb) if box_iou(pb, gb) >= 0.5 else 0.0),
        ("6. CLASS-AGNOSTIC time IoU>=0.3",
         lambda pb, gb, pl, gl: temporal_iou(pb, gb) if temporal_iou(pb, gb) >= 0.3 else 0.0),
    ]

    out = {"n_images": len(paths), "framings": {}, "per_class": {}}
    n_pred = sum(len(v) for v in preds_of.values())
    n_gt = sum(len(v) for v in gts_of.values())

    for label, ok in FRAMINGS:
        tp = 0
        hits = collections.Counter()
        gtc = collections.Counter()
        for stub in gts_of:
            t, h = greedy_match(preds_of[stub], gts_of[stub], ok)
            tp += t
            hits.update(h)
            for c, _ in gts_of[stub]:
                gtc[c] += 1
        p, r, f = prf(tp, n_pred, n_gt)
        out["framings"][label] = {"tp": tp, "n_pred": n_pred, "n_gt": n_gt,
                                  "P": p, "R": r, "F1": f}
        if label.startswith("3."):
            out["per_class"] = {NAMES[c]: {"recall": hits[c] / gtc[c] if gtc[c] else 0.0,
                                           "n_gt": gtc[c]} for c in sorted(gtc)}

    # ---------------- window-level screening: does this window contain an event?
    tp = fp = fn = tn = 0
    for stub in gts_of:
        g = len(gts_of[stub]) > 0
        p_ = len(preds_of[stub]) > 0
        if g and p_:
            tp += 1
        elif g and not p_:
            fn += 1
        elif p_ and not g:
            fp += 1
        else:
            tn += 1
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    out["window_level"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                           "sensitivity": sens, "specificity": spec,
                           "precision": prec, "F1": f1,
                           "balanced_acc": (sens + spec) / 2}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    res = {}
    for k in args.folds:
        r = run_fold(k, args.limit)
        if r:
            res[str(k)] = r
            json.dump(res, open(OUT_JSON, "w"), indent=1)   # resumable

    if not res:
        print("no folds evaluated")
        return

    print("\n" + "=" * 78)
    print("ALTERNATIVE FRAMINGS - mean over %d folds" % len(res))
    print("=" * 78)
    keys = list(next(iter(res.values()))["framings"].keys())
    print("%-44s %7s %7s %7s" % ("framing", "P", "R", "F1"))
    for kk in keys:
        P = np.mean([res[f]["framings"][kk]["P"] for f in res])
        R = np.mean([res[f]["framings"][kk]["R"] for f in res])
        F = np.mean([res[f]["framings"][kk]["F1"] for f in res])
        print("%-44s %7.3f %7.3f %7.3f" % (kk, P, R, F))

    print("\nWINDOW-LEVEL SCREENING (does this 4 s window contain an event?)")
    for m in ("sensitivity", "specificity", "precision", "F1", "balanced_acc"):
        v = np.mean([res[f]["window_level"][m] for f in res])
        print("   %-14s %.3f" % (m, v))

    print("\nPER-CLASS RECALL at temporal IoU 0.3")
    for c in NAMES:
        vals = [res[f]["per_class"][c]["recall"] for f in res if c in res[f]["per_class"]]
        if vals:
            print("   %-14s %.3f" % (c, np.mean(vals)))

    print("\nwrote %s" % OUT_JSON)


if __name__ == "__main__":
    main()
