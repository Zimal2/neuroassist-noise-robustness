"""
ALTERNATIVE EVALUATION FRAMINGS FOR THE EEG DETECTOR
====================================================
Object-detection mAP@IoU0.5 is a harsh yardstick for this task, and it may be
understating a model that works. This script computes the framings actually
used in the clinical EEG literature, so the reporting choice can be made from
numbers rather than intuition.

IMPORTANT - THIS IS NOT METRIC SHOPPING.
Every framing below is computed and printed together. The point is to choose
the evaluation that matches the clinical question and then report it ALONGSIDE
the strict mAP, with the criterion stated explicitly. Picking whichever number
looks best and reporting only that would be misleading.

Framings computed:

  1. STRICT (current)      - class-aware, 2-D IoU >= 0.5. What mAP50 uses.
  2. TEMPORAL IoU          - overlap on the TIME axis only. An EEG event is a
                             time interval on a set of channels; the vertical
                             extent is a rendering artefact of how we chose to
                             draw the montage. Temporal overlap is arguably the
                             more meaningful criterion, and it is what
                             event-based EEG scoring normally uses.
  3. ANY-OVERLAP           - detection counts if it touches the event at all.
                             The loosest criterion in common use for spike
                             detection.
  4. CLASS-AGNOSTIC        - "is there an abnormal event here", ignoring which
                             type. Relevant if the paper's claim is event
                             detection rather than fine-grained typing.
  5. WINDOW-LEVEL          - does this 10-second window contain any event?
                             Sensitivity / specificity / F1. This is how
                             clinical screening tools are usually reported.
  6. MERGED CLASSES        - epileptiform (Sharp Wave, Sharp and Slow Wave,
                             Spike and Wave, Polyspike) vs slowing (Delta Slow
                             Wave). A clinically standard 2-way split.

Usage:  python alternative_metrics.py
"""

import os
import sys
import glob
import pickle
from collections import Counter, defaultdict

import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not found! pip install ultralytics")
    sys.exit(1)

MODEL_PATH = ("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/"
              "eeg_yolo_runs/train_yolov8s_render_640/weights/best.pt")
DATA_YAML = "yolo_dataset_v6/data.yaml"
IMAGE_DIR = "yolo_dataset_v6/images/test"
LABEL_DIR = "yolo_dataset_v6/labels/test"

CONF = 0.25
IOU_NMS = 0.6

EPILEPTIFORM = {"Sharp Wave", "Sharp and Slow Wave", "Spike and Wave", "Polyspike"}
SLOWING = {"Delta Slow Wave"}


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
    """1-D IoU on the x (time) axis only."""
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    union = (a[2]-a[0]) + (b[2]-b[0]) - inter
    return inter / union if union > 0 else 0.0


def temporal_overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) > 0


def greedy_match(preds, gts, ok):
    """Greedy one-to-one matching. preds/gts are (label, box). `ok(p, g)` is the
    acceptance test. Returns (n_matched, matched_gt_labels)."""
    used = [False] * len(preds)
    n = 0
    labels = []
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
            n += 1
            labels.append(gl)
    return n, labels


def prf(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    f = 2*p*r/(p+r) if (p+r) else 0.0
    return p, r, f


def main():
    with open("eeg_data/class_mapping.pkl", "rb") as f:
        cm = pickle.load(f)
    id2name = {v: k for k, v in cm.items()}

    paths = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.jpg")))
    print(f"Scoring {len(paths)} test images with {os.path.basename(MODEL_PATH)}\n")

    model = YOLO(MODEL_PATH)

    all_preds, all_gts = [], []
    for start in range(0, len(paths), 64):
        chunk = paths[start:start+64]
        res = model.predict(source=chunk, save=False, conf=CONF, iou=IOU_NMS,
                            verbose=False)
        for p, r in zip(chunk, res):
            h, w = r.orig_shape
            preds = []
            if r.boxes is not None:
                for b in r.boxes:
                    preds.append((id2name.get(int(b.cls[0]), "?"),
                                  [float(v) for v in b.xyxy[0].cpu().numpy()]))
            gts = []
            lp = os.path.join(LABEL_DIR,
                              os.path.splitext(os.path.basename(p))[0] + ".txt")
            if os.path.exists(lp):
                for line in open(lp):
                    q = line.split()
                    if len(q) != 5:
                        continue
                    c, xc, yc, bw, bh = int(q[0]), *[float(v) for v in q[1:]]
                    gts.append((id2name.get(c, "?"),
                                [(xc-bw/2)*w, (yc-bh/2)*h, (xc+bw/2)*w, (yc+bh/2)*h]))
            all_preds.append(preds)
            all_gts.append(gts)
        print(f"  {min(start+64, len(paths))}/{len(paths)}", end="\r")

    n_pred = sum(len(p) for p in all_preds)
    n_gt = sum(len(g) for g in all_gts)
    print(" " * 40, end="\r")
    print(f"predictions {n_pred} | ground-truth events {n_gt}\n")

    # ---------- event-level framings ----------
    same = lambda pl, gl: pl == gl
    framings = [
        ("1. STRICT  class-aware, 2-D IoU>=0.5",
         lambda pb, gb, pl, gl: box_iou(pb, gb) if same(pl, gl) and box_iou(pb, gb) >= 0.5 else 0.0),
        ("2. TEMPORAL IoU>=0.5, class-aware",
         lambda pb, gb, pl, gl: temporal_iou(pb, gb) if same(pl, gl) and temporal_iou(pb, gb) >= 0.5 else 0.0),
        ("3. TEMPORAL IoU>=0.3, class-aware",
         lambda pb, gb, pl, gl: temporal_iou(pb, gb) if same(pl, gl) and temporal_iou(pb, gb) >= 0.3 else 0.0),
        ("4. ANY temporal overlap, class-aware",
         lambda pb, gb, pl, gl: 1.0 if same(pl, gl) and temporal_overlap(pb, gb) else 0.0),
        ("5. CLASS-AGNOSTIC, 2-D IoU>=0.5",
         lambda pb, gb, pl, gl: box_iou(pb, gb) if box_iou(pb, gb) >= 0.5 else 0.0),
        ("6. CLASS-AGNOSTIC, temporal IoU>=0.3",
         lambda pb, gb, pl, gl: temporal_iou(pb, gb) if temporal_iou(pb, gb) >= 0.3 else 0.0),
        ("7. CLASS-AGNOSTIC, any temporal overlap",
         lambda pb, gb, pl, gl: 1.0 if temporal_overlap(pb, gb) else 0.0),
    ]

    print("=" * 82)
    print("EVENT-LEVEL DETECTION under different matching criteria")
    print("=" * 82)
    print(f"{'criterion':<44}{'P':>9}{'R':>9}{'F1':>9}")
    print("-" * 82)
    for name, ok in framings:
        tp = sum(greedy_match(p, g, ok)[0] for p, g in zip(all_preds, all_gts))
        p, r, f = prf(tp, n_pred, n_gt)
        print(f"{name:<44}{p:>9.3f}{r:>9.3f}{f:>9.3f}")

    # ---------- merged 2-class ----------
    def group(lbl):
        return "epileptiform" if lbl in EPILEPTIFORM else "slowing"
    mp = [[(group(l), b) for l, b in p] for p in all_preds]
    mg = [[(group(l), b) for l, b in g] for g in all_gts]
    print("\n" + "=" * 82)
    print("MERGED 2 CLASSES (epileptiform vs slowing)")
    print("=" * 82)
    print(f"{'criterion':<44}{'P':>9}{'R':>9}{'F1':>9}")
    print("-" * 82)
    for name, ok in framings[:4]:
        tp = sum(greedy_match(p, g, ok)[0] for p, g in zip(mp, mg))
        p, r, f = prf(tp, n_pred, n_gt)
        print(f"{name:<44}{p:>9.3f}{r:>9.3f}{f:>9.3f}")

    # ---------- window-level screening ----------
    print("\n" + "=" * 82)
    print("WINDOW-LEVEL SCREENING  (does this 10 s window contain any event?)")
    print("=" * 82)
    tp = sum(1 for p, g in zip(all_preds, all_gts) if p and g)
    fp = sum(1 for p, g in zip(all_preds, all_gts) if p and not g)
    fn = sum(1 for p, g in zip(all_preds, all_gts) if not p and g)
    tn = sum(1 for p, g in zip(all_preds, all_gts) if not p and not g)
    sens = tp/(tp+fn) if (tp+fn) else 0
    spec = tn/(tn+fp) if (tn+fp) else 0
    prec = tp/(tp+fp) if (tp+fp) else 0
    f1 = 2*prec*sens/(prec+sens) if (prec+sens) else 0
    acc = (tp+tn)/len(all_preds)
    bal = (sens+spec)/2
    print(f"  TP {tp}   FP {fp}   FN {fn}   TN {tn}")
    print(f"  Sensitivity (recall) : {sens:.3f}")
    print(f"  Specificity          : {spec:.3f}")
    print(f"  Precision (PPV)      : {prec:.3f}")
    print(f"  F1                   : {f1:.3f}")
    print(f"  Accuracy             : {acc:.3f}")
    print(f"  Balanced accuracy    : {bal:.3f}")

    # ---------- ultralytics class-agnostic mAP ----------
    print("\n" + "=" * 82)
    print("ULTRALYTICS mAP, class-agnostic (single_cls=True)")
    print("=" * 82)
    r = YOLO(MODEL_PATH).val(data=DATA_YAML, split="test", imgsz=640, batch=16,
                             device=0, iou=IOU_NMS, single_cls=True,
                             verbose=False, plots=False)
    print(f"  P {float(r.box.mp):.3f}  R {float(r.box.mr):.3f}  "
          f"mAP50 {float(r.box.map50):.3f}  mAP50-95 {float(r.box.map):.3f}")

    print("\n" + "=" * 82)
    print("Report the criterion you choose EXPLICITLY, and give the strict")
    print("mAP alongside it. Do not present only the most favourable row.")
    print("=" * 82)


if __name__ == "__main__":
    main()
