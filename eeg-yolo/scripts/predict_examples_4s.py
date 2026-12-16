"""
VISUAL TEST OF THE TRAINED 4-SECOND MODEL
=========================================
Draws what the model actually predicts on held-out test windows, next to the
ground truth, so the numbers can be sanity-checked by eye.

  GREEN dashed = annotator's box (ground truth)
  RED solid    = model prediction, with class and confidence

Sampled deliberately, not just the first N alphabetically: a quota per class
plus some pure-background windows, so the sheet shows hits, misses and false
alarms rather than whichever class happens to sort first.

Uses fold 4's weights on fold 4's TEST split - recordings the model has never
seen in training or validation.

Usage:
    python3 predict_examples_4s.py                 # 24 examples at conf 0.15
    python3 predict_examples_4s.py --conf 0.08 --n 40
"""

import argparse
import collections
import glob
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from PIL import Image

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
COLORS = {"Epileptiform": "#D62728", "Slowing": "#1F77B4", "Low Voltage": "#2CA02C"}
OUT = "prediction_examples"


def load_gt(stub, lbl_dir):
    p = os.path.join(lbl_dir, stub + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as fh:
        for line in fh:
            t = line.split()
            if len(t) == 5:
                out.append((int(t[0]), *[float(x) for x in t[1:]]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.15,
                    help="0.15 = sweep-optimal for event-level F1")
    ap.add_argument("--n", type=int, default=24)
    args = ap.parse_args()

    from ultralytics import YOLO

    dset = "yolo_dataset_merged4s_clean_fold%d" % args.fold
    img_dir = os.path.join(dset, "images", "test")
    lbl_dir = os.path.join(dset, "labels", "test")
    weights = "%s/train_yolov8s_merged4s_cv%d/weights/best.pt" % (RUNS, args.fold)

    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    print("fold %d test: %d images, conf=%.2f" % (args.fold, len(paths), args.conf))

    # ---- deliberate sample: a quota per class, plus background -------------
    random.seed(0)
    random.shuffle(paths)
    per = max(1, args.n // 4)
    picked, got = [], collections.Counter()
    for p in paths:
        stub = os.path.basename(p)[:-4]
        gt = load_gt(stub, lbl_dir)
        key = NAMES[gt[0][0]] if gt else "background"
        if got[key] >= per:
            continue
        got[key] += 1
        picked.append((p, stub, gt))
        if len(picked) >= args.n:
            break
    print("sampled: %s" % dict(got))

    model = YOLO(weights)
    res = model.predict(source=[p for p, _, _ in picked], save=False,
                        conf=args.conf, iou=0.6, verbose=False, device=0)

    os.makedirs(OUT, exist_ok=True)
    cols, rows = 4, (len(picked) + 3) // 4
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.3 * rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]

    tally = collections.Counter()
    for ax, (path, stub, gt), r in zip(axes, picked, res):
        im = Image.open(path)
        W, H = im.size
        ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([])

        for c, xc, yc, w, h in gt:
            ax.add_patch(mpatches.Rectangle(
                ((xc - w/2) * W, (yc - h/2) * H), w * W, h * H,
                fill=False, edgecolor="#00A000", lw=2.0, linestyle="--"))

        npred = 0
        for b in r.boxes:
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            name = NAMES[int(b.cls[0])]
            conf = float(b.conf[0])
            npred += 1
            ax.add_patch(mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False,
                edgecolor=COLORS[name], lw=2.0))
            ax.text(x1 + 2, max(y1 - 4, 10), "%s %.2f" % (name[:4], conf),
                    color="white", fontsize=7,
                    bbox=dict(facecolor=COLORS[name], edgecolor="none", pad=1))

        truth = NAMES[gt[0][0]] if gt else "background"
        if gt and npred:
            verdict, tally["found"] = "detected", tally["found"] + 1
        elif gt and not npred:
            verdict, tally["missed"] = "MISSED", tally["missed"] + 1
        elif npred and not gt:
            verdict, tally["false alarm"] = "FALSE ALARM", tally["false alarm"] + 1
        else:
            verdict, tally["correct reject"] = "correct reject", tally["correct reject"] + 1

        ax.set_title("%s\ntruth: %s (%d) | pred: %d | %s"
                     % (stub[:26], truth, len(gt), npred, verdict), fontsize=8)

    for ax in axes[len(picked):]:
        ax.axis("off")

    fig.suptitle("Fold %d test set - green dashed = annotator, coloured = model "
                 "(conf %.2f)" % (args.fold, args.conf), fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out = os.path.join(OUT, "examples_fold%d_conf%.2f.jpg" % (args.fold, args.conf))
    fig.savefig(out, dpi=110, pil_kwargs={"quality": 90})
    print("\nwrote %s" % out)
    print("tally over the %d sampled windows: %s" % (len(picked), dict(tally)))
    print("NOTE: this sample is quota-balanced across classes, so the ratios "
          "here are NOT the corpus-wide rates - use conf_sweep_4s_results.json "
          "for those.")


if __name__ == "__main__":
    main()
