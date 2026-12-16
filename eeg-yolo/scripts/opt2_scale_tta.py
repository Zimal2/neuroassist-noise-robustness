"""
OPTIMISATION 2 - MULTI-SCALE TTA WITHOUT THE FLIP  (fold 4, no retraining)
==========================================================================
PROJECT_NOTES lists TTA under CANNOT WORK at -0.0186 mAP50. The reason recorded
there is specific: Ultralytics' `augment=True` runs multiple scales AND A
HORIZONTAL FLIP, and a horizontal flip reverses time. Training sets fliplr=0
precisely because time direction is meaningful in an EEG, so the flipped pass is
out-of-distribution and poisons the merge.

That indicts the FLIP, not the scales - and scale-only TTA was never tested.
This runs the same model at three input sizes with no flip, merges by NMS, and
scores detection F1 against the single-scale baseline.

If it fails too, TTA is closed for good and the notes can say so on evidence
rather than inference.

Usage:  python3 opt2_scale_tta.py
Output: opt2_scale_tta_results.json
"""
import glob, json, os, pickle
import numpy as np

RUN = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8s_merged4s_cv4/weights/best.pt"
DIR = "yolo_dataset_merged4s_clean_fold4"
SCALES = [544, 640, 768]
CONFS = [0.08, 0.10, 0.15, 0.20, 0.25]
NMS_IOU = 0.60
THR = 0.3
CACHE = "opt2_scale_tta_cache.pkl"


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    i = max(0.0, hi - lo)
    u = (a[2] - a[0]) + (b[2] - b[0]) - i
    return i / u if u > 0 else 0.0


def iou2d(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def nms(dets, iou_thr=NMS_IOU):
    """Class-wise greedy NMS over normalised boxes."""
    out = []
    for cls in {d[0] for d in dets}:
        cand = sorted([d for d in dets if d[0] == cls], key=lambda d: -d[1])
        keep = []
        for d in cand:
            if all(iou2d(d[2], k[2]) < iou_thr for k in keep):
                keep.append(d)
        out += keep
    return out


def score(preds, gts, conf, agnostic=True):
    tp = npred = ngt = 0
    for stub, gt in gts.items():
        pr = sorted([d for d in preds.get(stub, []) if d[1] >= conf], key=lambda d: -d[1])
        npred += len(pr); ngt += len(gt)
        used = set()
        for gc, gb in gt:
            best, bs = None, 0.0
            for pi, (pc, ps, pb) in enumerate(pr):
                if pi in used or (not agnostic and pc != gc):
                    continue
                v = tiou(pb, gb)
                if v >= THR and v > bs:
                    best, bs = pi, v
            if best is not None:
                used.add(best); tp += 1
    P = tp / npred if npred else 0.0
    R = tp / ngt if ngt else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def main():
    gts = {}
    for lp in glob.glob(os.path.join(DIR, "labels/test/*.txt")):
        stub = os.path.splitext(os.path.basename(lp))[0]
        rows = []
        for ln in open(lp):
            p = ln.split()
            if len(p) == 5:
                c = int(p[0]); xc, yc, w, h = map(float, p[1:])
                rows.append((c, (xc-w/2, yc-h/2, xc+w/2, yc+h/2)))
        gts[stub] = rows
    print("test images %d" % len(gts), flush=True)

    if os.path.exists(CACHE):
        single, multi = pickle.load(open(CACHE, "rb")); print("using cache")
    else:
        from ultralytics import YOLO
        m = YOLO(RUN)
        imgs = sorted(glob.glob(os.path.join(DIR, "images/test/*.jpg")))
        per_scale = {}
        # CHECKPOINT PER SCALE. The first attempt completed all three scales and
        # then lost everything when the machine rebooted, because the cache was
        # only written at the end. This machine crashes (PROJECT_NOTES 6.2h), so
        # each scale is saved as soon as it finishes and reloaded on restart.
        for s in SCALES:
            part = "opt2_scale_%d.pkl" % s
            if os.path.exists(part):
                per_scale[s] = pickle.load(open(part, "rb"))
                print("  scale %d: loaded checkpoint (%d imgs)" % (s, len(per_scale[s])), flush=True)
                continue
            print("  scale %d ..." % s, flush=True)
            got = {}
            for i in range(0, len(imgs), 32):
                ch = imgs[i:i+32]
                for pth, r in zip(ch, m.predict(ch, imgsz=s, conf=0.02, iou=NMS_IOU,
                                                device=0, verbose=False)):
                    stub = os.path.splitext(os.path.basename(pth))[0]
                    got[stub] = [(int(b.cls.item()), float(b.conf.item()),
                                  tuple(b.xyxyn[0].tolist())) for b in r.boxes]
                if i % 8192 == 0:
                    print("     %d/%d" % (i, len(imgs)), flush=True)
            pickle.dump(got, open(part, "wb"))
            per_scale[s] = got
            print("  scale %d: checkpointed" % s, flush=True)
        single = per_scale[640]
        multi = {}
        for stub in single:
            allbx = []
            for s in SCALES:
                allbx += per_scale[s].get(stub, [])
            multi[stub] = nms(allbx)
        pickle.dump((single, multi), open(CACHE, "wb"))

    print("\nDETECTION F1 (temporal IoU 0.3, class-agnostic), fold 4 test\n")
    print("  %-6s %10s %10s %10s" % ("conf", "single 640", "3-scale TTA", "delta"))
    bs = bm = (0, 0)
    res = {}
    for c in CONFS:
        a = score(single, gts, c); b = score(multi, gts, c)
        if a[2] > bs[1]: bs = (c, a[2])
        if b[2] > bm[1]: bm = (c, b[2])
        res[str(c)] = {"single": a, "tta": b}
        print("  %-6.2f %10.3f %10.3f %+10.3f" % (c, a[2], b[2], b[2]-a[2]))
    print("\n  BEST single %.3f @ %.2f  |  BEST TTA %.3f @ %.2f  ->  %+.4f"
          % (bs[1], bs[0], bm[1], bm[0], bm[1]-bs[1]))
    json.dump({"per_conf": res, "best_single": bs, "best_tta": bm},
              open("opt2_scale_tta_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
