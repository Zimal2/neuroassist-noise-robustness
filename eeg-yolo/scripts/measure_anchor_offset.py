"""
IS THE SUB-SECOND ANCHOR JITTER REAL?  (2026-08-21)
===================================================
`PROJECT_NOTES.md` §6.1 claims every recording's boxes are displaced by an
unknown constant in [0, 1) s, because `File Start` is written to the whole
second while events carry milliseconds. That claim caps strict mAP50 at
~0.35-0.57 and is the justification for reporting temporal-IoU metrics as
primary. It has never been tested against the data - it was inferred from the
CSV format alone.

Prompted by a real observation: 24 of 1,278 CSVs DO carry a millisecond field on
`File Start`, and every one of them reads `:000`. Two readings:

  A. `:000` is a placeholder the exporter writes when it has no sub-second
     information -> the jitter is real, boxes are displaced.
  B. Acquisition genuinely starts on whole-second boundaries -> `File Start` is
     exact, there is no jitter, and the 0.371 mAP50 is the model's own ceiling,
     not the labels'.

These predict different things about the model's errors, so they are separable.

METHOD
------
The model only ever sees the signal, so it puts a box where the waveform
actually is. Ground truth sits at (true position + delta_i) for recording i.
Training pairs carry random delta, so the model learns the mean; for a test
recording,

    median(pred_centre - gt_centre)  ~=  E[delta] - delta_i

i.e. a per-recording CONSTANT. So:

  * Under A (delta ~ U[0,1) s), per-recording median offsets spread over
    roughly +-0.5 s, sd ~0.29 s.
  * Under B, they cluster at 0 and the only spread is model noise.

Spread alone is not enough - the model is noisy. So we also measure the noise
floor directly: split each recording's matched pairs into two halves and take
the difference of their medians. That is what a *zero*-offset recording would
show. If between-recording spread is much larger than that floor, a real
per-recording constant exists.

Runs on the cached predictions (`conf_sweep_cache_fold*.pkl`) - CPU only, no
GPU, no re-inference.

Usage:  python3 measure_anchor_offset.py
"""

import collections
import os
import pickle
import random
import statistics
import sys

CACHE = "conf_sweep_cache_fold%d.pkl"
WINDOW_SEC = 4.0
CONF = 0.15            # the tuned operating point
MIN_PAIRS = 8          # recordings with fewer matched pairs are too noisy
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]


def rec_id(img_key):
    """'ffh_2023_0000005_w0007' -> 'ffh_2023_0000005'  (also handles _e0053)."""
    return img_key.rsplit("_", 1)[0]


def centre(b):
    return (b[0] + b[2]) / 2.0


def temporal_iou(a, b):
    lo = max(a[0], b[0])
    hi = min(a[2], b[2])
    inter = max(0.0, hi - lo)
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def collect(rule="iou", min_dur=0.0):
    """-> {rec_id: [offset_seconds, ...]} over all folds' test splits.

    rule='iou'      : match on temporal IoU >= 0.30.
    rule='nearest'  : match on nearest centre, no overlap requirement.

    The two exist because 'iou' has a selection effect that biases the whole
    measurement toward zero: a badly displaced box fails the IoU test and is
    dropped, so the surviving pairs are the ones that already agree. 'nearest'
    removes that - any prediction claims the closest same-class ground truth in
    the window however far off it is - at the cost of admitting some pairs that
    are not really the same event. If both rules agree, neither artefact is
    driving the answer.

    min_dur filters to ground-truth events at least that many seconds long,
    since short events are the ones an IoU rule truncates soonest.
    """
    per_rec = collections.defaultdict(list)
    n_img = n_pair = 0
    for k in range(5):
        p = CACHE % k
        if not os.path.exists(p):
            print("  fold %d: no cache, skipped" % k)
            continue
        preds, gts = pickle.load(open(p, "rb"))
        for key, gt in gts.items():
            if not gt:
                continue
            pr = [d for d in preds.get(key, []) if d[1] >= CONF]
            if not pr:
                continue
            n_img += 1
            used = set()
            for cls, score, box in sorted(pr, key=lambda d: -d[1]):
                best, best_score = None, None
                for gi, g in enumerate(gt):
                    if gi in used:
                        continue
                    gcls, gbox = g[0], g[1]
                    if gcls != cls:
                        continue
                    if (gbox[2] - gbox[0]) * WINDOW_SEC < min_dur:
                        continue
                    if rule == "iou":
                        s = temporal_iou(box, gbox)
                        if best_score is None or s > best_score:
                            best, best_score = gi, s
                    else:
                        s = -abs(centre(box) - centre(gbox))
                        if best_score is None or s > best_score:
                            best, best_score = gi, s
                if best is None:
                    continue
                if rule == "iou" and best_score < 0.30:
                    continue
                used.add(best)
                off = (centre(box) - centre(gt[best][1])) * WINDOW_SEC
                per_rec[rec_id(key)].append(off)
                n_pair += 1
        print("  fold %d: cached" % k)
    print("\nmatched %d pairs across %d images, %d recordings"
          % (n_pair, n_img, len(per_rec)))
    return per_rec


def describe(xs, label):
    xs = sorted(xs)
    n = len(xs)
    q1 = xs[n // 4]
    q3 = xs[(3 * n) // 4]
    print("  %-34s n=%-5d median %+.3f s | sd %.3f | IQR %.3f  [%+.2f, %+.2f]"
          % (label, n, statistics.median(xs),
             statistics.pstdev(xs), q3 - q1, xs[int(0.05 * n)], xs[int(0.95 * n)]))
    return statistics.pstdev(xs), q3 - q1


def analyse(per_rec, tag):
    """Return (sd_between, sd_noise, real_sd) or None if too little data."""
    usable = {r: v for r, v in per_rec.items() if len(v) >= MIN_PAIRS}
    if len(usable) < 30:
        print("  %s: only %d usable recordings - skipped" % (tag, len(usable)))
        return None
    meds = [statistics.median(v) for v in usable.values()]
    sd_between, _ = describe(meds, tag + " / between recordings")

    rng = random.Random(0)
    halves = []
    for v in usable.values():
        v = v[:]
        rng.shuffle(v)
        h = len(v) // 2
        if h >= 4:
            halves.append(statistics.median(v[:h]) - statistics.median(v[h:]))
    sd_noise, _ = describe(halves, tag + " / split-half noise")
    sd_noise /= 2.0
    excess = sd_between ** 2 - sd_noise ** 2
    real_sd = excess ** 0.5 if excess > 0 else 0.0
    print("  %-34s excess (real) sd = %.3f s   [%d recordings]\n"
          % (tag + " / VERDICT", real_sd, len(usable)))
    return sd_between, sd_noise, real_sd, statistics.median(meds), len(usable)


def main():
    print(__doc__.split("Usage:")[0])
    print("=" * 72)
    print("ROBUSTNESS: the same measurement under three matching rules")
    print("=" * 72)
    print("If the answer depends on the rule, the rule is what is being measured.\n")

    variants = [
        ("iou>=0.30", dict(rule="iou")),
        ("nearest-centre", dict(rule="nearest")),
        ("nearest, gt>=2.0s", dict(rule="nearest", min_dur=2.0)),
    ]
    results = {}
    for tag, kw in variants:
        print("-" * 72)
        print("rule: %s" % tag)
        print("-" * 72)
        r = analyse(collect(**kw), tag)
        if r:
            results[tag] = r

    print("=" * 72)
    print("SUMMARY OF ROBUSTNESS PASS")
    print("=" * 72)
    print("  %-22s %10s %10s %10s" % ("rule", "sd_between", "sd_noise", "REAL sd"))
    for tag, (sb, sn, rs, med, n) in results.items():
        print("  %-22s %10.3f %10.3f %10.3f" % (tag, sb, sn, rs))
    print("\n  predicted under A (delta ~ U[0,1) s) : 0.289 s")
    print("  predicted under B (no jitter)        : 0.000 s")
    worst = max(r[2] for r in results.values())
    print("\n  worst case across rules: %.3f s = %.0f%% of the jitter prediction"
          % (worst, 100 * worst / 0.289))

    print("\n" + "=" * 72)
    print("DETAIL (primary rule: temporal IoU >= 0.30)")
    print("=" * 72)
    per_rec = collect()
    usable = {r: v for r, v in per_rec.items() if len(v) >= MIN_PAIRS}
    print("recordings with >=%d matched pairs: %d" % (MIN_PAIRS, len(usable)))
    if len(usable) < 30:
        print("\nNOT ENOUGH DATA - cannot conclude.")
        return 1

    print("\n" + "=" * 72)
    print("1. PER-RECORDING MEDIAN OFFSET  (pred centre - gt centre)")
    print("=" * 72)
    meds = [statistics.median(v) for v in usable.values()]
    sd_between, iqr_between = describe(meds, "between recordings")

    print("\n" + "=" * 72)
    print("2. NOISE FLOOR - same measurement, split-half within each recording")
    print("=" * 72)
    print("  what a recording with NO offset would show, given this model's noise\n")
    rng = random.Random(0)
    halves = []
    for v in usable.values():
        v = v[:]
        rng.shuffle(v)
        h = len(v) // 2
        if h >= 4:
            halves.append(statistics.median(v[:h]) - statistics.median(v[h:]))
    # a split-half difference has ~sqrt(2)x the sd of a single half-median, and
    # each half has ~sqrt(2)x the sd of the full median -> divide by 2
    sd_noise, iqr_noise = describe(halves, "split-half difference")
    sd_noise /= 2.0
    print("  -> implied noise floor on a per-recording median: sd %.3f s" % sd_noise)

    print("\n" + "=" * 72)
    print("3. VERDICT")
    print("=" * 72)
    excess = (sd_between ** 2) - (sd_noise ** 2)
    real_sd = excess ** 0.5 if excess > 0 else 0.0
    print("  between-recording sd : %.3f s" % sd_between)
    print("  model-noise sd       : %.3f s" % sd_noise)
    print("  excess (real spread) : %.3f s" % real_sd)
    print("  predicted under A (delta ~ U[0,1)) : 0.289 s")
    print("  predicted under B (no jitter)      : 0.000 s")

    ratio = real_sd / 0.289
    print()
    if real_sd < 0.08:
        print("  ==> Consistent with B. No per-recording constant is detectable.")
        print("      The jitter claim in PROJECT_NOTES.md §6.1 is NOT supported by")
        print("      the model's own errors, and the mAP50 ceiling argument that")
        print("      rests on it needs to be withdrawn or re-derived.")
    elif ratio > 0.6:
        print("  ==> Consistent with A. A real per-recording constant of about")
        print("      %.2f s is present - close to the %.2f s a uniform [0,1) s"
              % (real_sd, 0.289))
        print("      offset predicts. The §6.1 ceiling argument is supported.")
    else:
        print("  ==> INTERMEDIATE (%.0f%% of what a full [0,1) s jitter predicts)."
              % (100 * ratio))
        print("      Some per-recording displacement exists but smaller than §6.1")
        print("      assumes. The ceiling is real but should be re-derived at")
        print("      sd %.2f s rather than quoted at the full 0.35-0.57 range." % real_sd)

    print("\n  Caveat: this measures displacement of ANY per-recording origin -")
    print("  clock jitter, annotator lag, and systematic early/late marking are")
    print("  not separable here. It bounds the total, which is what the ceiling")
    print("  argument actually needs.")

    # is the mean shifted? (truncation would bias one way, rounding would not)
    print("\n  Grand median of per-recording medians: %+.3f s" % statistics.median(meds))
    print("  (a truncated `File Start` predicts a consistent one-sided bias;")
    print("   round-to-nearest predicts a symmetric spread about 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
