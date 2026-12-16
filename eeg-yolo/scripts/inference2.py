"""
EEG EVENT DETECTION - INFERENCE WITH ANNOTATED OUTPUT IMAGES
===========================================================
Runs the trained detector on pre-rendered EEG waveform images and writes out
copies with bounding boxes drawn on them, so you can SEE what was detected
rather than only reading aggregate metrics.

  - solid coloured box + "Class 87%"  = model prediction
  - thin cyan box + "GT: Class"       = ground truth (when labels are available)

CRITICAL - MODEL AND RENDER STYLE MUST MATCH
--------------------------------------------
The current best model (train_yolov8s_render_640) was trained on the v6
rendering: per-channel amplitude 70 with a 6-colour channel cycle, produced by
render_v6.py. Feeding it the OLD all-black amplitude-150 images collapses it
from mAP50 0.432 to 0.032 - the two renderings are different visual domains.

So: use yolo_dataset_v6/ with the render_640 model, and yolo_dataset_v2/ with
any of the older models. MODEL_PATH and IMAGE_DIR below are set as a matched
pair; change them together, never one alone. The script checks this and warns.

NOTE ON METRICS
---------------
The counts printed here are raw detections at a single confidence threshold,
useful for eyeballing behaviour. For rigorous precision/recall/mAP use
model.val() with the data.yaml and split=test - that does proper IoU matching
across all thresholds.

Usage:
    python inference2.py                    # test split, default settings
    python inference2.py <image_or_dir>     # explicit source
"""

import os
import sys
import glob
import pickle
from collections import Counter, defaultdict

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("ultralytics not found! pip install ultralytics")
    sys.exit(1)

# =========================
# CONFIGURATION
# =========================

# --- MATCHED PAIR: model and the render style it was trained on ---
MODEL_PATH = ("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/"
              "eeg_yolo_runs/train_yolov8s_render_640/weights/best.pt")
IMAGE_DIR = "yolo_dataset_v6/images/test"
EXPECTED_VARIANT = "v6"          # render style this model needs

OUT_DIR = "predictions_v6"

# 0.35 chosen from a threshold sweep on the test set: it is the peak of
# event-level F1 (0.529) and cuts false-alarm windows from 142 to 99, at the
# cost of 0.05 recall. 0.25 leaves ~22% of predictions below 0.35 confidence,
# which is what produced the visibly noisy example images.
#   conf  precision  recall   F1     false-alarm windows
#   0.25    0.480    0.556   0.515          142
#   0.35    0.555    0.505   0.529           99
#   0.50    0.662    0.406   0.504           49
# Raise toward 0.50 for cleaner demo figures, lower toward 0.25 to miss less.
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.6              # NMS
IMG_FORMAT = "jpg"

DRAW_GROUND_TRUTH = True         # overlay GT boxes where labels exist

# Which images to write out:
#   "detections" - only images where the model predicted something
#   "any"        - images with a prediction OR a ground-truth box (shows misses)
#   "all"        - everything, including empty background windows
SAVE_MODE = "any"

MAX_IMAGES = None                # e.g. 200 for a quick look; None = all

# =========================
# STYLING
# =========================

CLASS_COLORS_HEX = {
    "Delta Slow Wave": "#00A0FF",
    "Polyspike": "#FF00FF",
    "Sharp Wave": "#FF2020",
    "Sharp and Slow Wave": "#FF8000",
    "Spike and Wave": "#00E000",
}
GT_COLOR_HEX = "#00FFFF"
DEFAULT_HEX = "#FF0000"

BOX_THICKNESS = 3
GT_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_THICK = 2


def hex_to_bgr(h):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def draw_label(img, text, x, y, bgr, above=True):
    """Text on a filled background so it stays readable over the waveform."""
    (tw, th), base = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICK)
    pad = 4
    ty = y - pad if above else y + th + 2 * pad
    ty = max(th + 2 * pad, min(ty, img.shape[0] - pad))
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))
    cv2.rectangle(img, (x, ty - th - 2 * pad), (x + tw + 2 * pad, ty), bgr, -1)
    cv2.putText(img, text, (x + pad, ty - pad), FONT, FONT_SCALE,
                (255, 255, 255), FONT_THICK, cv2.LINE_AA)


def iou(a, b):
    """IoU of two [x1,y1,x2,y2] boxes."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# =========================
# SETUP
# =========================

def resolve_source():
    src = sys.argv[1].strip().strip('"').strip("'") if len(sys.argv) > 1 else IMAGE_DIR
    if not os.path.exists(src):
        print(f"Path not found: {src}")
        sys.exit(1)
    if os.path.isdir(src):
        paths = sorted(glob.glob(os.path.join(src, f"*.{IMG_FORMAT}")))
        if not paths:
            print(f"No .{IMG_FORMAT} files in {src}")
            sys.exit(1)
        return paths, src
    return [src], os.path.dirname(src)


def load_gt(image_path, labels_dir, class_id_to_name, w, h):
    """Ground-truth boxes as (name, [x1,y1,x2,y2]) in pixel coords."""
    if labels_dir is None:
        return []
    stub = os.path.splitext(os.path.basename(image_path))[0]
    p = os.path.join(labels_dir, f"{stub}.txt")
    if not os.path.exists(p):
        return []
    out = []
    for line in open(p):
        parts = line.split()
        if len(parts) != 5:
            continue
        c, xc, yc, bw, bh = int(parts[0]), *[float(v) for v in parts[1:]]
        x1 = (xc - bw / 2) * w
        y1 = (yc - bh / 2) * h
        x2 = (xc + bw / 2) * w
        y2 = (yc + bh / 2) * h
        out.append((class_id_to_name.get(c, f"class{c}"), [x1, y1, x2, y2]))
    return out


def main():
    with open("eeg_data/class_mapping.pkl", "rb") as f:
        class_map = pickle.load(f)
    id2name = {v: k for k, v in class_map.items()}

    if not os.path.exists(MODEL_PATH):
        print(f"Model not found: {MODEL_PATH}")
        sys.exit(1)

    image_paths, source_dir = resolve_source()
    if MAX_IMAGES:
        image_paths = image_paths[:MAX_IMAGES]

    # Guard the model/render pairing - the single easiest way to get a
    # silently terrible result here.
    if EXPECTED_VARIANT and EXPECTED_VARIANT not in source_dir:
        print("=" * 78)
        print(f"WARNING: this model was trained on the '{EXPECTED_VARIANT}' "
              f"render style, but the images come from:")
        print(f"  {source_dir}")
        print("If that folder holds a different rendering, detections will be")
        print("near-zero. Match the model to its render style.")
        print("=" * 78)

    labels_dir = None
    if DRAW_GROUND_TRUTH:
        cand = source_dir.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
        if cand != source_dir and os.path.isdir(cand):
            labels_dir = cand

    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 78)
    print("EEG EVENT DETECTION - ANNOTATED INFERENCE")
    print("=" * 78)
    print(f"model      : {MODEL_PATH}")
    print(f"images     : {source_dir}  ({len(image_paths)} files)")
    print(f"labels     : {labels_dir or '(none - no ground truth overlay)'}")
    print(f"conf / iou : {CONFIDENCE_THRESHOLD} / {IOU_THRESHOLD}")
    print(f"output     : {OUT_DIR}/")
    print("=" * 78)

    model = YOLO(MODEL_PATH)

    pred_counts = Counter()
    gt_counts = Counter()
    matched_counts = Counter()
    n_saved = 0
    n_with_pred = 0
    n_with_gt = 0
    per_image = []

    # Predict in batches to keep memory flat over thousands of images.
    BATCH = 64
    for start in range(0, len(image_paths), BATCH):
        chunk = image_paths[start:start + BATCH]
        results = model.predict(source=chunk, save=False,
                                conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD,
                                verbose=False)

        # Do NOT trust r.path for the filename - Ultralytics renames it to
        # "image0.jpg" in some cases, which silently breaks label lookup.
        # Results come back in input order, so zip instead.
        for img_path, r in zip(chunk, results):
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]

            preds = []
            if r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    cid = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    xyxy = [float(v) for v in box.xyxy[0].cpu().numpy()]
                    preds.append((id2name.get(cid, f"class{cid}"), conf, xyxy))

            gts = load_gt(img_path, labels_dir, id2name, w, h)

            for name, _, _ in preds:
                pred_counts[name] += 1
            for name, _ in gts:
                gt_counts[name] += 1
            if preds:
                n_with_pred += 1
            if gts:
                n_with_gt += 1

            # Which predictions overlap a same-class GT box (IoU >= 0.5)?
            hit = [False] * len(preds)
            for gi, (gname, gbox) in enumerate(gts):
                best, bj = 0.0, -1
                for j, (pname, _, pbox) in enumerate(preds):
                    if pname != gname or hit[j]:
                        continue
                    v = iou(pbox, gbox)
                    if v > best:
                        best, bj = v, j
                if bj >= 0 and best >= 0.5:
                    hit[bj] = True
                    matched_counts[gname] += 1

            keep = (SAVE_MODE == "all"
                    or (SAVE_MODE == "detections" and preds)
                    or (SAVE_MODE == "any" and (preds or gts)))

            if keep:
                # Ground truth first, so predictions draw on top.
                for gname, gbox in gts:
                    x1, y1, x2, y2 = [int(round(v)) for v in gbox]
                    c = hex_to_bgr(GT_COLOR_HEX)
                    cv2.rectangle(img, (x1, y1), (x2, y2), c, GT_THICKNESS)
                    draw_label(img, f"GT: {gname}", x1, y2 + 4, c, above=False)

                for pname, conf, pbox in preds:
                    x1, y1, x2, y2 = [int(round(v)) for v in pbox]
                    c = hex_to_bgr(CLASS_COLORS_HEX.get(pname, DEFAULT_HEX))
                    cv2.rectangle(img, (x1, y1), (x2, y2), c, BOX_THICKNESS)
                    draw_label(img, f"{pname} {conf:.0%}", x1, y1, c, above=True)

                banner = f"{os.path.basename(img_path)}   pred={len(preds)}  gt={len(gts)}"
                draw_label(img, banner, 6, 28, (40, 40, 40), above=True)

                out_name = os.path.splitext(os.path.basename(img_path))[0] + "_det.jpg"
                cv2.imwrite(os.path.join(OUT_DIR, out_name), img,
                            [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                n_saved += 1

            per_image.append((os.path.basename(img_path), len(preds), len(gts)))

        done = min(start + BATCH, len(image_paths))
        print(f"  processed {done}/{len(image_paths)}  saved {n_saved}", end="\r")

    # =========================
    # SUMMARY
    # =========================
    print(" " * 70, end="\r")
    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"Images processed        : {len(image_paths)}")
    print(f"Annotated images saved  : {n_saved}  -> {OUT_DIR}/")
    print(f"Images with a detection : {n_with_pred}")
    if labels_dir:
        print(f"Images with ground truth: {n_with_gt}")
    print(f"Total predicted boxes   : {sum(pred_counts.values())}")
    if labels_dir:
        print(f"Total ground-truth boxes: {sum(gt_counts.values())}")

    print(f"\n{'class':<24}{'predicted':>11}{'ground truth':>14}"
          f"{'matched':>10}{'recall':>9}")
    print("-" * 78)
    for name in sorted(set(pred_counts) | set(gt_counts)):
        p, g, m = pred_counts[name], gt_counts[name], matched_counts[name]
        rec = f"{m/g:.1%}" if g else "-"
        print(f"{name:<24}{p:>11}{g:>14}{m:>10}{rec:>9}")
    tp, tg, tm = (sum(pred_counts.values()), sum(gt_counts.values()),
                  sum(matched_counts.values()))
    print("-" * 78)
    print(f"{'TOTAL':<24}{tp:>11}{tg:>14}{tm:>10}"
          f"{(f'{tm/tg:.1%}' if tg else '-'):>9}")

    print("\nLegend:  solid coloured box = prediction (class + confidence)")
    if labels_dir:
        print("         thin cyan box       = ground truth")
        print("\n'matched' = predictions overlapping a same-class GT box at "
              "IoU >= 0.5,\nat this single confidence threshold. For proper "
              "mAP use model.val(split='test').")
    print("=" * 78)


if __name__ == "__main__":
    main()
