"""
FOCAL RECALL: v1 render vs v2 render  (fold 4 test split)
=========================================================
The v2 render exists to recover one thing: the amplitude cue that defines a
FOCAL event. Overall mAP50 is a poor readout for that - focal boxes are only
~29% of the corpus, so focal recall can move a lot while mAP50 barely twitches.
This scores the split the change actually targets.

Baseline to beat (v1, measured from the CV caches):
    focal recall 0.388   generalized recall 0.586   overall mAP50 0.4079

Usage:  python3 compare_focal_v2.py
"""
import collections, os, pickle, sys
from ultralytics import YOLO

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
CONF = 0.15
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
V1_CACHE = "conf_sweep_cache_fold4.pkl"


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, hi - lo)
    u = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / u if u > 0 else 0.0


def bucket(box):
    h = box[3] - box[1]
    return "focal" if h < 0.20 else ("generalized" if h >= 0.80 else "mid")


def score(preds, gts):
    """preds/gts: {stub: [(cls, conf, box)]} / {stub: [(cls, box)]}"""
    n = collections.Counter(); hit = collections.Counter()
    for stub, gt in gts.items():
        if not gt:
            continue
        pr = sorted([d for d in preds.get(stub, []) if d[1] >= CONF],
                    key=lambda d: -d[1])
        used = set()
        for cls, box in gt:
            b = bucket(box)
            n[b] += 1
            best, bs = None, 0.0
            for pi, (c, s, pb) in enumerate(pr):
                if pi in used or c != cls:
                    continue
                v = tiou(pb, box)
                if v >= 0.3 and v > bs:
                    best, bs = pi, v
            if best is not None:
                used.add(best); hit[b] += 1
    return n, hit


def report(tag, n, hit):
    tot = sum(n.values()); th = sum(hit.values())
    print("\n%s" % tag)
    for b in ("focal", "mid", "generalized"):
        if n[b]:
            print("   %-12s %7d events   recall %.3f" % (b, n[b], hit[b] / n[b]))
    print("   %-12s %7d events   recall %.3f" % ("ALL", tot, th / tot if tot else 0))
    return {b: (hit[b] / n[b] if n[b] else 0.0) for b in n}


def main():
    # ---- v1 from the existing cache
    p1, g1 = pickle.load(open(V1_CACHE, "rb"))
    gts = {k: [(g[0], g[1]) for g in v] for k, v in g1.items()}
    n1, h1 = score(p1, gts)
    r1 = report("v1 render (per-channel scaling, 21 channels)", n1, h1)

    # ---- v2: run inference on the v2 fold-4 test split
    w = os.path.join(RUNS, "train_yolov8s_merged4s_v2_cv4/weights/best.pt")
    if not os.path.exists(w):
        print("\nv2 weights not found yet: %s" % w)
        return 1
    data = "yolo_dataset_merged4s_v2_clean_fold4/data.yaml"
    print("\nrunning v2 inference (this takes a few minutes)...")
    m = YOLO(w)
    res = m.val(data=data, split="test", device=0, conf=0.02, iou=0.60,
                verbose=False, plots=False, save_json=False)
    print("v2 fold-4 TEST  mAP50 %.4f  mAP50-95 %.4f  P %.3f  R %.3f"
          % (res.box.map50, res.box.map, res.box.mp, res.box.mr))
    print("v1 fold-4 TEST  mAP50 0.4079  mAP50-95 0.2730  P 0.507  R 0.436")

    # per-image predictions for the focal split
    import glob
    from ultralytics.utils.ops import xyxy2xywhn  # noqa: F401  (kept explicit)
    preds2 = {}
    imgs = sorted(glob.glob("yolo_dataset_merged4s_v2_clean_fold4/images/test/*.jpg"))
    print("scoring %d test images for the focal split..." % len(imgs))
    for i in range(0, len(imgs), 256):
        chunk = imgs[i:i + 256]
        for pth, r in zip(chunk, m.predict(chunk, conf=0.02, iou=0.60,
                                           device=0, verbose=False, stream=False)):
            stub = os.path.splitext(os.path.basename(pth))[0]
            out = []
            for b in r.boxes:
                x1, y1, x2, y2 = (b.xyxyn[0].tolist())
                out.append((int(b.cls.item()), float(b.conf.item()), (x1, y1, x2, y2)))
            preds2[stub] = out
    # v2 ground truth == v1 ground truth in TIME, but y differs (19 vs 21 rows).
    # Read it from the v2 label files instead of reusing v1's.
    gts2 = {}
    for lp in glob.glob("yolo_dataset_merged4s_v2_clean_fold4/labels/test/*.txt"):
        stub = os.path.splitext(os.path.basename(lp))[0]
        rows = []
        for ln in open(lp):
            p = ln.split()
            if len(p) != 5:
                continue
            c, xc, yc, w_, h_ = int(p[0]), *map(float, p[1:])
            rows.append((c, (xc - w_ / 2, yc - h_ / 2, xc + w_ / 2, yc + h_ / 2)))
        gts2[stub] = rows
    n2, h2 = score(preds2, gts2)
    r2 = report("v2 render (joint scaling, 19 channels)", n2, h2)

    print("\n" + "=" * 66)
    print("DELTA (v2 - v1), the number this change was made for")
    print("=" * 66)
    for b in ("focal", "mid", "generalized"):
        print("   %-12s %+.3f   (%.3f -> %.3f)" % (b, r2.get(b, 0) - r1.get(b, 0),
                                                   r1.get(b, 0), r2.get(b, 0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
