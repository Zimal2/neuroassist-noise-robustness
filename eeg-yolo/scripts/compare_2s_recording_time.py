"""
2 s vs 4 s, SCORED IN RECORDING TIME  (the only sound comparison)
=================================================================
mAP50 cannot be compared across window lengths. Same recordings, same events:
the 4 s test split has 27,615 GT boxes, the 2 s split has 36,774 - because an
event spanning several windows is counted once PER WINDOW. Shortening the window
inflates the box count, changes the background ratio, and changes the detection
task. The 2 s "0.446 vs 0.398" is therefore suggestive, not a result.

This scores both models the way a clinician would judge them: merge every
prediction back onto the RECORDING's timeline, merge overlapping same-class
detections, and match against the recording's actual events. Window length then
cancels out entirely.

Usage:  python3 compare_2s_recording_time.py
Output: compare_2s_recording_time.json
"""
import glob, json, os, pickle, sys
import collections

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
CONFS = [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
THR, MERGE_GAP = 0.3, 0.25

MODELS = [
    ("4s_seed0",   "train_yolov8s_merged4s_cv4",       "yolo_dataset_merged4s_clean_fold4",    "eeg_data/merged_annotations4s_clean.json",    4.0),
    ("4s_seed101", "train_yolov8s_merged4s_s101_cv4",  "yolo_dataset_merged4s_clean_fold4",    "eeg_data/merged_annotations4s_clean.json",    4.0),
    ("4s_seed202", "train_yolov8s_merged4s_s202_cv4",  "yolo_dataset_merged4s_clean_fold4",    "eeg_data/merged_annotations4s_clean.json",    4.0),
    ("2s_seed0",   "train_yolov8s_merged2s_cv4",       "yolo_dataset_merged4s_2s_clean_fold4", "eeg_data/merged_annotations2s_clean.json",    2.0),
    ("2s_seed101", "train_yolov8s_merged2s_s101_cv4",  "yolo_dataset_merged4s_2s_clean_fold4", "eeg_data/merged_annotations2s_clean.json",    2.0),
    ("2s_seed202", "train_yolov8s_merged2s_s202_cv4",  "yolo_dataset_merged4s_2s_clean_fold4", "eeg_data/merged_annotations2s_clean.json",    2.0),
]


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    i = max(0.0, hi - lo)
    u = (a[1] - a[0]) + (b[1] - b[0]) - i
    return i / u if u > 0 else 0.0


def merge(evs, gap=MERGE_GAP):
    out = []
    for t0, t1, c in sorted(evs):
        prev = next((o for o in reversed(out) if o[2] == c), None)
        if prev is not None and t0 - prev[1] <= gap:
            prev[1] = max(prev[1], t1)
        else:
            out.append([t0, t1, c])
    return [tuple(o) for o in out]


def infer(tag, run, dsdir, annfile, wsec):
    """-> {rec_id: [(t0,t1,cls)]} predictions and ground truth, in RECORDING seconds."""
    cache = "rt_cache_%s.pkl" % tag
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    w = {x["stub"]: x for x in json.load(open(annfile))["windows"]}
    gt = collections.defaultdict(list)
    for lp in glob.glob(os.path.join(dsdir, "labels/test/*.txt")):
        stub = os.path.splitext(os.path.basename(lp))[0]
        info = w.get(stub)
        if not info:
            continue
        for ln in open(lp):
            p = ln.split()
            if len(p) == 5:
                c = int(p[0]); xc, _, ww, _ = map(float, p[1:])
                gt[info["rec_id"]].append((info["t0"] + (xc - ww / 2) * wsec,
                                           info["t0"] + (xc + ww / 2) * wsec, NAMES[c]))
    from ultralytics import YOLO
    m = YOLO(os.path.join(RUNS, run, "weights/best.pt"))
    imgs = sorted(glob.glob(os.path.join(dsdir, "images/test/*.jpg")))
    pr = collections.defaultdict(list)
    print("  %s: %d images" % (tag, len(imgs)), flush=True)
    # One image in the 2 s test split (1 of 86,235) is a truncated JPEG - almost
    # certainly written while the machine was unstable. Skip unreadable files
    # rather than losing the whole run to it; at 1-in-86k it cannot move the F1.
    from PIL import Image
    ok = []
    for f in imgs:
        try:
            with Image.open(f) as im:
                im.load()
            ok.append(f)
        except Exception:
            print("     skipping unreadable %s" % os.path.basename(f), flush=True)
    imgs = ok
    for i in range(0, len(imgs), 32):
        ch = imgs[i:i + 32]
        for pth, r in zip(ch, m.predict(ch, conf=0.02, iou=0.60, device=0, verbose=False)):
            stub = os.path.splitext(os.path.basename(pth))[0]
            info = w.get(stub)
            if not info:
                continue
            for b in r.boxes:
                x1, _, x2, _ = b.xyxyn[0].tolist()
                pr[info["rec_id"]].append((info["t0"] + x1 * wsec, info["t0"] + x2 * wsec,
                                           NAMES[int(b.cls.item())], float(b.conf.item())))
    out = (dict(pr), {k: merge(v) for k, v in gt.items()})
    pickle.dump(out, open(cache, "wb"))
    return out


def score(pr, gt, conf, agnostic=True):
    tp = npred = ngt = 0
    for rec, g in gt.items():
        p = merge([(a, b, c) for a, b, c, s in pr.get(rec, []) if s >= conf])
        npred += len(p); ngt += len(g)
        used = set()
        for gt0, gt1, gc in g:
            best, bs = None, 0.0
            for i, (p0, p1, pc) in enumerate(p):
                if i in used or (not agnostic and pc != gc):
                    continue
                v = tiou((p0, p1), (gt0, gt1))
                if v >= THR and v > bs:
                    best, bs = i, v
            if best is not None:
                used.add(best); tp += 1
    P = tp / npred if npred else 0.0
    R = tp / ngt if ngt else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def main():
    res = {}
    for tag, run, dsdir, ann, wsec in MODELS:
        if not os.path.exists(os.path.join(RUNS, run, "weights/best.pt")):
            print("  %s: weights missing, skipped" % tag); continue
        pr, gt = infer(tag, run, dsdir, ann, wsec)
        best = (0, 0, 0, 0)
        for c in CONFS:
            P, R, F = score(pr, gt, c)
            if F > best[3]:
                best = (c, P, R, F)
        res[tag] = {"conf": best[0], "P": best[1], "R": best[2], "F1": best[3],
                    "n_gt_events": sum(len(v) for v in gt.values())}
        print("  %-12s best F1 %.4f (P %.3f R %.3f) @conf %.2f | %d GT events"
              % (tag, best[3], best[1], best[2], best[0], res[tag]["n_gt_events"]), flush=True)

    print("\n" + "=" * 64)
    print("DETECTION F1 IN RECORDING TIME (window length cancels out)")
    print("=" * 64)
    import statistics as st
    for grp in ("4s", "2s"):
        v = [res[k]["F1"] for k in res if k.startswith(grp)]
        if v:
            print("  %s: %s  mean %.4f%s" % (grp, [round(x, 4) for x in v], st.mean(v),
                  ("  sd %.4f" % st.stdev(v)) if len(v) > 1 else ""))
    a = [res[k]["F1"] for k in res if k.startswith("4s")]
    b = [res[k]["F1"] for k in res if k.startswith("2s")]
    if a and b:
        d = st.mean(b) - st.mean(a)
        print("\n  2s - 4s = %+.4f" % d)
        if len(a) > 1 and len(b) > 1:
            se = (st.stdev(a)**2/len(a) + st.stdev(b)**2/len(b)) ** 0.5
            print("  SE of difference %.4f -> %.1f sigma" % (se, abs(d)/se if se else 0))
    json.dump(res, open("compare_2s_recording_time.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
