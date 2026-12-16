"""
Detection F1 of the single-class model vs the 3-class model scored class-agnostically.

The question: does a detector that isn't splitting capacity three ways FIND events
better? The comparable baseline is the 3-class model's CLASS-AGNOSTIC event F1 of
0.598 (5-fold) / measured per-fold here - not its 0.408 class-aware mAP50.

Both sides are matched identically: greedy best-overlap, temporal IoU >= 0.3,
class ignored. Inference floor 0.02 (lower trips the NMS time limit - see notes).
"""
import glob, json, os, pickle, sys
CONFS = [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
RUN = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8s_merged4s_1c_cv4/weights/best.pt"
DIR = "yolo_dataset_merged4s_clean_fold4"
CACHE = "eval_1c_cache.pkl"


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    i = max(0.0, hi - lo)
    u = (a[2] - a[0]) + (b[2] - b[0]) - i
    return i / u if u > 0 else 0.0


def score(preds, gts, conf, thr=0.3):
    tp = npred = ngt = 0
    for stub, gt in gts.items():
        pr = sorted([d for d in preds.get(stub, []) if d[1] >= conf], key=lambda d: -d[1])
        npred += len(pr); ngt += len(gt)
        used = set()
        for gb in gt:
            best, bs = None, 0.0
            for pi, (_, _, pb) in enumerate(pr):
                if pi in used:
                    continue
                v = tiou(pb, gb)
                if v >= thr and v > bs:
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
                xc, yc, w, h = map(float, p[1:])
                rows.append((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2))
        gts[stub] = rows
    print("test images %d, gt boxes %d" % (len(gts), sum(len(v) for v in gts.values())))

    if os.path.exists(CACHE):
        preds = pickle.load(open(CACHE, "rb")); print("using cached predictions")
    else:
        from ultralytics import YOLO
        m = YOLO(RUN)
        imgs = sorted(glob.glob(os.path.join(DIR, "images/test/*.jpg")))
        preds = {}
        print("running inference on %d images..." % len(imgs), flush=True)
        for i in range(0, len(imgs), 32):
            ch = imgs[i:i + 32]
            for pth, r in zip(ch, m.predict(ch, conf=0.02, iou=0.60, device=0, verbose=False)):
                stub = os.path.splitext(os.path.basename(pth))[0]
                preds[stub] = [(0, float(b.conf.item()), tuple(b.xyxyn[0].tolist()))
                               for b in r.boxes]
            if i % 8192 == 0:
                print("   %d/%d" % (i, len(imgs)), flush=True)
        pickle.dump(preds, open(CACHE, "wb"))

    # 3-class model, scored the same way (class ignored) from its own cache
    p3raw, g3raw = pickle.load(open("conf_sweep_cache_fold4.pkl", "rb"))
    g3 = {k: [g[1] for g in v] for k, v in g3raw.items()}

    print("\nDETECTION F1  (temporal IoU 0.3, class ignored, fold 4 test)\n")
    print("  %-6s %-24s %-24s" % ("conf", "3-class (class-agnostic)", "SINGLE-CLASS model"))
    print("  %-6s %7s %7s %7s  %7s %7s %7s" % ("", "P", "R", "F1", "P", "R", "F1"))
    best3 = best1 = (0, 0)
    for c in CONFS:
        a = score(p3raw, g3, c)
        b = score(preds, gts, c)
        if a[2] > best3[1]: best3 = (c, a[2])
        if b[2] > best1[1]: best1 = (c, b[2])
        print("  %-6.2f %7.3f %7.3f %7.3f  %7.3f %7.3f %7.3f" % (c, *a, *b))
    print("\n  BEST 3-class     %.3f @ conf %.2f" % (best3[1], best3[0]))
    print("  BEST single-class %.3f @ conf %.2f" % (best1[1], best1[0]))
    print("  delta            %+.3f" % (best1[1] - best3[1]))
    json.dump({"best_3class": best3, "best_1class": best1},
              open("eval_1c_results.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
