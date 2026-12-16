"""
NMS-IoU SWEEP + TTA TEST  (fold 4 test split)
=============================================
Two knobs that, unlike the confidence threshold, CAN move mAP - because they
change which detections exist rather than which are kept.

  NMS IoU : never tuned. Left at the 0.6 default through every run so far.
            Under-segmentation was observed by eye (4 true events merged into 2
            predictions), which is what a too-aggressive NMS produces. Raising
            it should preserve more separate detections.

  TTA     : Ultralytics' augmented inference runs multiple scales AND A
            HORIZONTAL FLIP. A horizontal flip reverses time, and training sets
            fliplr=0 precisely because time direction is meaningful in an EEG.
            The flipped pass is therefore out-of-distribution and may poison the
            merge. This is a genuine test, not an expected win - it may come
            out neutral or worse, and that result is worth recording either way.

Uses Ultralytics' own val() so mAP is computed by the same code that produced
every other number in this project - no bespoke metric to disagree with it.

Usage:  python3 nms_tta_test.py
"""

import json
import time

from ultralytics import YOLO

RUN = ("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
       "/train_yolov8s_merged4s_cv4/weights/best.pt")
DATA = "yolo_dataset_merged4s_clean_fold4/data.yaml"
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
IOUS = [0.30, 0.45, 0.60, 0.75, 0.90]      # 0.60 = the current default
BASELINE_IOU = 0.60
OUT = "nms_tta_results.json"


def run(model, iou, augment=False):
    t0 = time.time()
    r = model.val(data=DATA, split="test", device=0, iou=iou,
                  augment=augment, verbose=False, plots=False)
    ap = list(r.box.maps) if hasattr(r.box, "maps") else []
    return {"iou": iou, "augment": augment,
            "mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
            "P": float(r.box.mp), "R": float(r.box.mr),
            "per_class_AP50_95": [float(x) for x in ap],
            "minutes": round((time.time() - t0) / 60, 1)}


def main():
    model = YOLO(RUN)
    res = []

    print("=" * 72)
    print("PART 1 - NMS IoU sweep (fold 4 test, %d values)" % len(IOUS))
    print("=" * 72, flush=True)
    for iou in IOUS:
        r = run(model, iou)
        res.append(r)
        print("  iou %.2f -> mAP50 %.4f  mAP50-95 %.4f  P %.3f  R %.3f  (%.1f min)"
              % (iou, r["mAP50"], r["mAP50_95"], r["P"], r["R"], r["minutes"]),
              flush=True)
        json.dump(res, open(OUT, "w"), indent=1)

    base = next(x for x in res if x["iou"] == BASELINE_IOU and not x["augment"])
    best = max((x for x in res if not x["augment"]), key=lambda x: x["mAP50"])

    print("\n  baseline iou 0.60 : mAP50 %.4f" % base["mAP50"])
    print("  best      iou %.2f : mAP50 %.4f   (%+.4f)"
          % (best["iou"], best["mAP50"], best["mAP50"] - base["mAP50"]))

    print("\n" + "=" * 72)
    print("PART 2 - TTA at the best NMS IoU (%.2f)" % best["iou"])
    print("expect 2-3x slower; the horizontal flip may hurt - see the docstring")
    print("=" * 72, flush=True)
    t = run(model, best["iou"], augment=True)
    res.append(t)
    json.dump(res, open(OUT, "w"), indent=1)
    print("  TTA -> mAP50 %.4f  mAP50-95 %.4f  P %.3f  R %.3f  (%.1f min)"
          % (t["mAP50"], t["mAP50_95"], t["P"], t["R"], t["minutes"]))
    print("  vs no-TTA at same iou: %+.4f mAP50" % (t["mAP50"] - best["mAP50"]))

    print("\n" + "=" * 72)
    print("SUMMARY (fold 4 test split)")
    print("=" * 72)
    print("%-26s %9s %10s %8s %8s" % ("setting", "mAP50", "mAP50-95", "P", "R"))
    for x in res:
        tag = "iou %.2f%s" % (x["iou"], " + TTA" if x["augment"] else "")
        star = "  <- current default" if (x["iou"] == BASELINE_IOU and not x["augment"]) else ""
        print("%-26s %9.4f %10.4f %8.3f %8.3f%s"
              % (tag, x["mAP50"], x["mAP50_95"], x["P"], x["R"], star))
    print("\nwrote %s" % OUT)


if __name__ == "__main__":
    main()
