"""
WHERE IS THE MISSING RECALL?  - offline diagnostics from the sweep caches
=========================================================================
No GPU, no re-inference. Answers two questions that decide what is worth
retraining for:

  1. FOCALITY. 63% of annotations name all 19 channels (box height ~0.87) and
     21% name exactly one (height <0.20). If the focal events are where the
     misses concentrate, that is a specific target. If recall is flat across
     both, focality is a red herring.

  2. BOX WIDTH BIAS. The example sheet suggested predictions are wider in time
     than the annotator's boxes. A systematic width bias lowers IoU even when
     the detection is genuinely correct, and would be fixable by loss weighting
     rather than more data.

Usage:  python3 diagnose_4s.py [--conf 0.15]
"""

import argparse
import collections
import pickle
import os

import numpy as np

NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
CACHE = "conf_sweep_cache_fold%d.pkl"


def temporal_iou(a, b):
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--iou", type=float, default=0.3)
    args = ap.parse_args()

    # focality buckets by ground-truth box height
    BUCKETS = [("focal (h<0.20)", 0.0, 0.20),
               ("mid   (0.20-0.80)", 0.20, 0.80),
               ("generalized (h>=0.80)", 0.80, 1.01)]

    hit = collections.Counter()
    tot = collections.Counter()
    hit_c = collections.defaultdict(collections.Counter)
    tot_c = collections.defaultdict(collections.Counter)
    widths_gt, widths_pred, width_pairs = [], [], []

    nf = 0
    for k in range(5):
        if not os.path.exists(CACHE % k):
            continue
        nf += 1
        with open(CACHE % k, "rb") as fh:
            preds, gts = pickle.load(fh)

        for stub, gl in gts.items():
            pl = [p for p in preds.get(stub, []) if p[1] >= args.conf]
            for _c, _s, pb in pl:
                widths_pred.append(pb[2] - pb[0])

            used = [False] * len(pl)
            for gc, gb in gl:
                gh = gb[3] - gb[1]
                gw = gb[2] - gb[0]
                widths_gt.append(gw)
                bucket = next(b for b, lo, hi in BUCKETS if lo <= gh < hi)
                tot[bucket] += 1
                tot_c[NAMES[gc]][bucket] += 1

                best_j, best_v = -1, 0.0
                for j, (pc, _s, pb) in enumerate(pl):
                    if used[j] or pc != gc:
                        continue
                    v = temporal_iou(pb, gb)
                    if v >= args.iou and v > best_v:
                        best_v, best_j = v, j
                if best_j >= 0:
                    used[best_j] = True
                    hit[bucket] += 1
                    hit_c[NAMES[gc]][bucket] += 1
                    pb = pl[best_j][2]
                    width_pairs.append((gw, pb[2] - pb[0]))

    print("folds used: %d   conf=%.2f   temporal IoU>=%.2f\n" % (nf, args.conf, args.iou))

    print("=" * 66)
    print("1. RECALL BY FOCALITY")
    print("=" * 66)
    print("%-24s %9s %9s %8s" % ("ground-truth box", "events", "found", "recall"))
    for b, _lo, _hi in BUCKETS:
        if tot[b]:
            print("%-24s %9d %9d %7.3f" % (b, tot[b], hit[b], hit[b] / tot[b]))
    print("%-24s %9d %9d %7.3f" % ("ALL", sum(tot.values()), sum(hit.values()),
                                   sum(hit.values()) / max(sum(tot.values()), 1)))

    print("\nper class:")
    print("%-14s %-22s %8s %8s %7s" % ("class", "bucket", "events", "found", "recall"))
    for c in NAMES:
        for b, _lo, _hi in BUCKETS:
            if tot_c[c][b]:
                print("%-14s %-22s %8d %8d %6.3f"
                      % (c, b, tot_c[c][b], hit_c[c][b],
                         hit_c[c][b] / tot_c[c][b]))

    print("\n" + "=" * 66)
    print("2. BOX WIDTH (time axis, fraction of the 4 s window)")
    print("=" * 66)
    g = np.array(widths_gt)
    p = np.array(widths_pred)
    print("ground truth : n=%7d  median %.3f  mean %.3f" % (len(g), np.median(g), g.mean()))
    print("predictions  : n=%7d  median %.3f  mean %.3f" % (len(p), np.median(p), p.mean()))
    if width_pairs:
        wp = np.array(width_pairs)
        ratio = wp[:, 1] / np.maximum(wp[:, 0], 1e-6)
        print("\nmatched pairs only (n=%d):" % len(wp))
        print("   gt median   %.3f   pred median %.3f" % (np.median(wp[:, 0]), np.median(wp[:, 1])))
        print("   pred/gt width ratio: median %.2f   mean %.2f" % (np.median(ratio), ratio.mean()))
        print("   predictions wider than truth: %.1f%% of matches"
              % (100.0 * (ratio > 1).mean()))
        print("   >2x too wide: %.1f%%   >3x too wide: %.1f%%"
              % (100.0 * (ratio > 2).mean(), 100.0 * (ratio > 3).mean()))
        print("\n   If the median ratio is near 1.0 the boxes are well sized and the")
        print("   width observation from the example sheet was sampling, not bias.")


if __name__ == "__main__":
    main()
