"""
FULL METRIC SUITE: v1 vs v2 render, fold 4 test split
=====================================================
v2 gained +0.016 mAP50. mAP averages over all confidence thresholds; F1 is read
at ONE. And conf=0.15 was tuned on v1, so it is probably the wrong threshold for
v2. This sweeps both renders over the same grid, under identical rules, and
reports the best each can do - which is the fair comparison for a threshold
-dependent metric.

Metrics per threshold:
  * event F1, class-aware, temporal IoU >= 0.5 / 0.3, and any-overlap
  * window-level screening (does this 4 s window contain an event?)

Inference floor is 0.02, not 0.001: PROJECT_NOTES SS 3 records that lower floors
make NMS exceed its time limit and return incompletely filtered detections.

Usage:  python3 sweep_v2_metrics.py
Output: sweep_v2_results.json
"""
import glob, json, os, pickle, sys
import numpy as np

CONFS = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
V1_CACHE = "conf_sweep_cache_fold4.pkl"
V2_CACHE = "sweep_v2_cache_fold4.pkl"
V2_RUN = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8s_merged4s_v2_cv4/weights/best.pt"
V2_DIR = "yolo_dataset_merged4s_v2_clean_fold4"


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, hi - lo)
    u = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / u if u > 0 else 0.0


def iou2d(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def evaluate(preds, gts, conf):
    """Greedy best-overlap matching, one prediction consumed per ground truth."""
    res = {}
    for name, fn_, thr in (("strict2d_0.5", iou2d, 0.5),
                           ("temporal_0.5", tiou, 0.5),
                           ("temporal_0.3", tiou, 0.3),
                           ("any_overlap", tiou, None)):
        tp = npred = ngt = 0
        for stub, gt in gts.items():
            pr = sorted([d for d in preds.get(stub, []) if d[1] >= conf], key=lambda d: -d[1])
            npred += len(pr); ngt += len(gt)
            used = set()
            for gi, (gc, gb) in enumerate(gt):
                best, bs = None, 0.0
                for pi, (pc, ps, pb) in enumerate(pr):
                    if pi in used or pc != gc:
                        continue
                    v = fn_(pb, gb)
                    ok = (v > 0) if thr is None else (v >= thr)
                    if ok and v > bs:
                        best, bs = pi, v
                if best is not None:
                    used.add(best); tp += 1
        P = tp / npred if npred else 0.0
        R = tp / ngt if ngt else 0.0
        res[name] = {"P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0}
    # window-level screening, matching alt_metrics_4s.py exactly
    tp = fp = fn = tn = 0
    for stub, gt in gts.items():
        g = len(gt) > 0
        p_ = any(d[1] >= conf for d in preds.get(stub, []))
        if g and p_: tp += 1
        elif g: fn += 1
        elif p_: fp += 1
        else: tn += 1
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    res["window"] = {"sens": sens, "spec": spec, "prec": prec,
                     "F1": 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0}
    return res


def load_v2():
    if os.path.exists(V2_CACHE):
        print("using cached v2 predictions")
        return pickle.load(open(V2_CACHE, "rb"))
    from ultralytics import YOLO
    m = YOLO(V2_RUN)
    imgs = sorted(glob.glob(os.path.join(V2_DIR, "images/test/*.jpg")))
    print("running v2 inference on %d images (floor conf 0.02)..." % len(imgs))
    preds = {}
    # 32, not 512: the GPU is shared with another user's training job, and a
    # large predict() chunk OOMs against it. 32 costs nothing in wall time.
    for i in range(0, len(imgs), 32):
        chunk = imgs[i:i + 32]
        for pth, r in zip(chunk, m.predict(chunk, conf=0.02, iou=0.60, device=0,
                                           verbose=False)):
            stub = os.path.splitext(os.path.basename(pth))[0]
            preds[stub] = [(int(b.cls.item()), float(b.conf.item()),
                            tuple(b.xyxyn[0].tolist())) for b in r.boxes]
        if i % 8192 == 0:
            print("   %d/%d" % (i, len(imgs)), flush=True)
    gts = {}
    for lp in glob.glob(os.path.join(V2_DIR, "labels/test/*.txt")):
        stub = os.path.splitext(os.path.basename(lp))[0]
        rows = []
        for ln in open(lp):
            p = ln.split()
            if len(p) == 5:
                c = int(p[0]); xc, yc, w, h = map(float, p[1:])
                rows.append((c, (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)))
        gts[stub] = rows
    pickle.dump((preds, gts), open(V2_CACHE, "wb"))
    return preds, gts


def main():
    p1, g1raw = pickle.load(open(V1_CACHE, "rb"))
    g1 = {k: [(g[0], g[1]) for g in v] for k, v in g1raw.items()}
    p2, g2 = load_v2()
    print("v1 images %d | v2 images %d" % (len(g1), len(g2)))

    out = {}
    for tag, (pp, gg) in (("v1", (p1, g1)), ("v2", (p2, g2))):
        out[tag] = {str(c): evaluate(pp, gg, c) for c in CONFS}

    for framing, label in (("temporal_0.3", "EVENT F1  (temporal IoU 0.3)"),
                           ("temporal_0.5", "EVENT F1  (temporal IoU 0.5)"),
                           ("strict2d_0.5", "EVENT F1  (strict 2-D IoU 0.5)"),
                           ("window", "WINDOW-LEVEL SCREENING F1")):
        print("\n" + "=" * 62)
        print(label)
        print("=" * 62)
        print("  %-6s %10s %10s %10s" % ("conf", "v1 F1", "v2 F1", "delta"))
        best = {"v1": (0, 0), "v2": (0, 0)}
        for c in CONFS:
            a = out["v1"][str(c)][framing]["F1"]; b = out["v2"][str(c)][framing]["F1"]
            for t, v in (("v1", a), ("v2", b)):
                if v > best[t][1]:
                    best[t] = (c, v)
            print("  %-6.2f %10.3f %10.3f %+10.3f" % (c, a, b, b - a))
        print("  BEST   v1 %.3f @ conf %.2f   |   v2 %.3f @ conf %.2f   -> %+.3f"
              % (best["v1"][1], best["v1"][0], best["v2"][1], best["v2"][0],
                 best["v2"][1] - best["v1"][1]))

    json.dump(out, open("sweep_v2_results.json", "w"), indent=1)
    print("\nwrote sweep_v2_results.json")


if __name__ == "__main__":
    sys.exit(main())
