"""
THE HEADLINE NUMBER, SCORED IN RECORDING TIME, ALL 5 FOLDS
==========================================================
The reported detection F1 of 0.598 was computed PER WINDOW: an event spanning
three 4 s windows contributes three matchable boxes. That is the same counting
that made 2 s look +0.06 better than 4 s when it is not.

Within a fixed window length the per-window number is fine for COMPARING models
(all ablations share it), but as an ABSOLUTE headline it answers the wrong
question. A clinician cares about events in the recording, not window-instances.

This recomputes the headline the honest way across all 5 folds: merge every
prediction back onto the recording timeline, merge overlapping same-class
detections, match against the recording's own merged events.

Usage:  python3 headline_recording_time.py
Output: headline_recording_time.json
"""
import json, os, pickle, statistics as st, collections

NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
CONFS = [0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
WSEC, THR, GAP = 4.0, 0.3, 0.25


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    i = max(0.0, hi - lo)
    u = (a[1] - a[0]) + (b[1] - b[0]) - i
    return i / u if u > 0 else 0.0


def merge(evs, gap=GAP):
    out = []
    for t0, t1, c in sorted(evs):
        prev = next((o for o in reversed(out) if o[2] == c), None)
        if prev is not None and t0 - prev[1] <= gap:
            prev[1] = max(prev[1], t1)
        else:
            out.append([t0, t1, c])
    return [tuple(o) for o in out]


def score(pr, gt, conf, agnostic):
    tp = npred = ngt = 0
    for rec, g in gt.items():
        p = merge([(a, b, c) for a, b, c, s in pr.get(rec, []) if s >= conf])
        npred += len(p); ngt += len(g)
        used = set()
        for g0, g1, gc in g:
            best, bs = None, 0.0
            for i, (p0, p1, pc) in enumerate(p):
                if i in used or (not agnostic and pc != gc):
                    continue
                v = tiou((p0, p1), (g0, g1))
                if v >= THR and v > bs:
                    best, bs = i, v
            if best is not None:
                used.add(best); tp += 1
    P = tp / npred if npred else 0.0
    R = tp / ngt if ngt else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def main():
    W = {w["stub"]: w for w in
         json.load(open("eeg_data/merged_annotations4s_clean.json"))["windows"]}
    out = {}
    for agnostic, label in ((True, "DETECTION (class-agnostic)"),
                            (False, "CLASS-AWARE")):
        per_fold = []
        for k in range(5):
            p = "conf_sweep_cache_fold%d.pkl" % k
            if not os.path.exists(p):
                continue
            preds, gts = pickle.load(open(p, "rb"))
            PR = collections.defaultdict(list)
            GT = collections.defaultdict(list)
            for stub, g in gts.items():
                info = W.get(stub)
                if not info:
                    continue
                r, t0 = info["rec_id"], info["t0"]
                for cls, box in [(x[0], x[1]) for x in g]:
                    GT[r].append((t0 + box[0] * WSEC, t0 + box[2] * WSEC, NAMES[cls]))
                for cls, sc, box in preds.get(stub, []):
                    PR[r].append((t0 + box[0] * WSEC, t0 + box[2] * WSEC, NAMES[cls], sc))
            GT = {r: merge(v) for r, v in GT.items()}
            best = max((score(PR, GT, c, agnostic) + (c,) for c in CONFS), key=lambda x: x[2])
            per_fold.append(best)
            print("  fold %d: F1 %.4f (P %.3f R %.3f) @conf %.2f | %d events"
                  % (k, best[2], best[0], best[1], best[3],
                     sum(len(v) for v in GT.values())), flush=True)
        f1 = [x[2] for x in per_fold]
        out[label] = {"per_fold": [round(x, 4) for x in f1],
                      "mean": st.mean(f1), "sd": st.stdev(f1) if len(f1) > 1 else 0}
        print("  %s: mean %.4f +- %.4f\n" % (label, st.mean(f1), st.stdev(f1)))
    json.dump(out, open("headline_recording_time.json", "w"), indent=1)
    print("=" * 60)
    print("per-window numbers currently reported: detection 0.598 / class-aware 0.537")
    print("recording-time  : detection %.3f / class-aware %.3f"
          % (out["DETECTION (class-agnostic)"]["mean"], out["CLASS-AWARE"]["mean"]))


if __name__ == "__main__":
    main()
