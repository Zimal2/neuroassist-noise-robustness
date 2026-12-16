"""
OPTIMISATION 3 - MULTI-SEED ENSEMBLE (fold 4)
=============================================
Ensembling ACROSS FOLDS is leakage: fold k's test recordings are in three other
folds' training data (PROJECT_NOTES SS 0). Ensembling SEEDS WITHIN one fold is
valid - every member trained on exactly the same recordings, and none of them
saw the test set. The notes rate this the one well-established technique never
tried here (+2-5% typical).

Fuses merged4s_cv4 (seed 0) with merged4s_s101_cv4 and merged4s_s202_cv4 by
pooling detections and running class-wise NMS. Members that failed to train are
skipped, and the fusion is reported for however many survived.

Usage:  python3 opt3_seed_ensemble.py
Output: opt3_seed_ensemble_results.json
"""
import glob, json, os, pickle

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
MEMBERS = [("seed0", "train_yolov8s_merged4s_cv4"),
           ("seed101", "train_yolov8s_merged4s_s101_cv4"),
           ("seed202", "train_yolov8s_merged4s_s202_cv4")]
DIR = "yolo_dataset_merged4s_clean_fold4"
CONFS = [0.08, 0.10, 0.15, 0.20, 0.25]
THR, NMS_IOU = 0.3, 0.60
CACHE = "opt3_seed_cache.pkl"


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    i = max(0.0, hi - lo)
    u = (a[2]-a[0]) + (b[2]-b[0]) - i
    return i/u if u > 0 else 0.0


def iou2d(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1-x0)*(y1-y0)
    return inter/((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def nms(dets):
    out = []
    for cls in {d[0] for d in dets}:
        keep = []
        for d in sorted([x for x in dets if x[0] == cls], key=lambda x: -x[1]):
            if all(iou2d(d[2], k[2]) < NMS_IOU for k in keep):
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
    P = tp/npred if npred else 0.0
    R = tp/ngt if ngt else 0.0
    return P, R, (2*P*R/(P+R) if P+R else 0.0)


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

    avail = [(n, d) for n, d in MEMBERS
             if os.path.exists(os.path.join(RUNS, d, "weights/best.pt"))]
    print("ensemble members available: %s" % ", ".join(n for n, _ in avail))
    if len(avail) < 2:
        print("need >=2 members - nothing to fuse"); return

    if os.path.exists(CACHE):
        per = pickle.load(open(CACHE, "rb")); print("using cache")
    else:
        from ultralytics import YOLO
        imgs = sorted(glob.glob(os.path.join(DIR, "images/test/*.jpg")))
        per = {}
        for name, d in avail:
            # checkpoint per member - this machine reboots mid-run (SS 6.2h)
            part = "opt3_member_%s.pkl" % name
            if os.path.exists(part):
                per[name] = pickle.load(open(part, "rb"))
                print("  %s: loaded checkpoint" % name, flush=True)
                continue
            print("  inferring %s ..." % name, flush=True)
            m = YOLO(os.path.join(RUNS, d, "weights/best.pt"))
            got = {}
            for i in range(0, len(imgs), 32):
                ch = imgs[i:i+32]
                for pth, r in zip(ch, m.predict(ch, conf=0.02, iou=NMS_IOU,
                                                device=0, verbose=False)):
                    stub = os.path.splitext(os.path.basename(pth))[0]
                    got[stub] = [(int(b.cls.item()), float(b.conf.item()),
                                  tuple(b.xyxyn[0].tolist())) for b in r.boxes]
            pickle.dump(got, open(part, "wb"))
            per[name] = got
        pickle.dump(per, open(CACHE, "wb"))

    fused = {}
    for stub in gts:
        allbx = []
        for name in per:
            allbx += per[name].get(stub, [])
        fused[stub] = nms(allbx)

    print("\nDETECTION F1 (temporal IoU 0.3, class-agnostic), fold 4 test\n")
    hdr = "  %-6s" + " %10s" * (len(per) + 1)
    print(hdr % tuple(["conf"] + list(per) + ["ENSEMBLE"]))
    best = {k: (0, 0) for k in list(per) + ["ENSEMBLE"]}
    res = {}
    for c in CONFS:
        row, vals = [], {}
        for name in per:
            v = score(per[name], gts, c); vals[name] = v; row.append(v[2])
            if v[2] > best[name][1]: best[name] = (c, v[2])
        e = score(fused, gts, c); vals["ENSEMBLE"] = e; row.append(e[2])
        if e[2] > best["ENSEMBLE"][1]: best["ENSEMBLE"] = (c, e[2])
        res[str(c)] = {k: v for k, v in vals.items()}
        print(("  %-6.2f" + " %10.3f" * len(row)) % tuple([c] + row))
    print()
    for k, (c, v) in best.items():
        print("  BEST %-10s %.3f @ conf %.2f" % (k, v, c))
    solo = max(v for k, (c, v) in best.items() if k != "ENSEMBLE")
    print("\n  ENSEMBLE vs best single member: %+.4f" % (best["ENSEMBLE"][1] - solo))
    json.dump({"per_conf": res, "best": best}, open("opt3_seed_ensemble_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
