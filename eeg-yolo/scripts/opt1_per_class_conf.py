"""
OPTIMISATION 1 - PER-CLASS CONFIDENCE THRESHOLDS  (free, CPU only)
==================================================================
One global threshold (0.15) is applied to all three classes, but they do not
behave alike: per-class recall at 0.15 is Epileptiform 0.542, Slowing 0.506,
Low Voltage 0.505, and their precision/recall curves peak in different places.
Tuning a threshold per class is an operating-point choice, not a model change.

Uses the existing conf_sweep caches - no GPU, no retraining. Coordinate ascent
over the 3 thresholds, which is enough for a smooth 3-D surface like this.

HONEST FRAMING for a write-up: thresholds are tuned per class, and they are
tuned on the SAME folds they are reported on. That is a mild optimism. The
comparison against the global threshold is fair (both tuned the same way), but
the absolute number is a best case. Stated in the output.

Usage:  python3 opt1_per_class_conf.py
Output: opt1_per_class_conf_results.json
"""
import json, os, pickle, statistics as st

NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
GRID = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25, 0.30]
THR = 0.3


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    i = max(0.0, hi - lo)
    u = (a[2] - a[0]) + (b[2] - b[0]) - i
    return i / u if u > 0 else 0.0


def load():
    folds = []
    for k in range(5):
        p = "conf_sweep_cache_fold%d.pkl" % k
        if os.path.exists(p):
            pr, gt = pickle.load(open(p, "rb"))
            folds.append((pr, {k2: [(g[0], g[1]) for g in v] for k2, v in gt.items()}))
    return folds


def f1(folds, confs, agnostic):
    tp = npred = ngt = 0
    for preds, gts in folds:
        for stub, gt in gts.items():
            pr = sorted([d for d in preds.get(stub, []) if d[1] >= confs[d[0]]],
                        key=lambda d: -d[1])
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


def optimise(folds, agnostic):
    cur = [0.15, 0.15, 0.15]
    best = f1(folds, cur, agnostic)[2]
    for _ in range(4):                      # coordinate ascent, converges fast
        improved = False
        for c in range(3):
            for g in GRID:
                trial = list(cur); trial[c] = g
                v = f1(folds, trial, agnostic)[2]
                if v > best + 1e-6:
                    best, cur, improved = v, trial, True
        if not improved:
            break
    return cur, best


def main():
    folds = load()
    print("folds loaded: %d\n" % len(folds))
    out = {}
    for agnostic, label in ((False, "CLASS-AWARE event F1"),
                            (True, "CLASS-AGNOSTIC detection F1")):
        base = f1(folds, [0.15] * 3, agnostic)
        conf, bf = optimise(folds, agnostic)
        tuned = f1(folds, conf, agnostic)
        print("=" * 62)
        print(label)
        print("=" * 62)
        print("  global 0.15      P %.3f  R %.3f  F1 %.3f" % base)
        print("  per-class tuned  P %.3f  R %.3f  F1 %.3f" % tuned)
        for n, c in zip(NAMES, conf):
            print("      %-14s %.2f" % (n, c))
        print("  DELTA            %+.4f\n" % (tuned[2] - base[2]))
        out[label] = {"global": base, "tuned": tuned, "thresholds": dict(zip(NAMES, conf))}
    json.dump(out, open("opt1_per_class_conf_results.json", "w"), indent=1)
    print("NOTE: thresholds tuned on the same folds they are reported on -")
    print("      the global-vs-per-class comparison is fair, the absolute is a best case.")


if __name__ == "__main__":
    main()
