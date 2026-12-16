"""
WHY ARE FOCAL EVENTS MISSED?  - three competing hypotheses, tested offline
==========================================================================
Focal (single-channel) recall is 0.388 vs 0.586 for generalized. Before
spending ~20 h/fold on a bigger image, separate the possible causes:

  H1 TOO FEW PIXELS  - a focal box is ~30 px tall in 640 px. Fixed by a larger
                       or taller render.
  H2 TOO LITTLE EVIDENCE - one channel carries 1/19th the corroboration of a
                       generalized event. NOT fixable by any rendering change.
  H3 OCCLUSION       - neighbouring traces visually cover a single-channel
                       event. Fixed by more channel spacing, which is cheap.

TESTSb
-----
A) Recall by channel ROW POSITION. Rows 0 and 20 sit at the edges of the plot
   and have a neighbour on one side only; rows 1-19 are sandwiched. If edge
   rows are detected clearly better, H3 is live and the fix is spacing, not
   resolution.

B) Recall vs NUMBER OF CHANNELS the event spans (1, 2, 3, ... 19). Pixel height
   and evidence both rise together here, so this cannot separate H1 from H2 on
   its own - but the SHAPE matters. A smooth climb from 1 to 19 suggests
   evidence; a step change once the box clears the detector's minimum size
   suggests pixels.

C) Recall per named channel, to see whether specific electrodes are systematically
   missed (a montage/position effect rather than a size effect).

Geometry is inverted from the box itself, so no CSV re-parsing is needed:
  single channel i  ->  y_center = 1 - (i+1)/(n+1)
  span of s rows    ->  height   = (s - 1 + PAD) / (n + 1)
with n=21 channels and PAD=CHANNEL_BOX_PAD_FACTOR=1.15.

Usage:  python3 diagnose_focal.py [--conf 0.15]
"""

import argparse
import collections
import os
import pickle

import numpy as np

import build_merged_dataset as B

NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
CACHE = "conf_sweep_cache_fold%d.pkl"
NCH = len(B.STD_CHANNELS)              # 21
PAD = B.CHANNEL_BOX_PAD_FACTOR         # 1.15


def temporal_iou(a, b):
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def span_from_height(h):
    """height -> number of channel rows the box covers (1..NCH)."""
    s = h * (NCH + 1) - PAD + 1
    return int(round(min(max(s, 1), NCH)))


def row_from_ycenter(yc):
    """y-centre -> channel row index, valid for single-row boxes."""
    i = (1.0 - yc) * (NCH + 1) - 1.0
    return int(round(min(max(i, 0), NCH - 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--iou", type=float, default=0.3)
    args = ap.parse_args()

    hit_row, tot_row = collections.Counter(), collections.Counter()
    hit_span, tot_span = collections.Counter(), collections.Counter()
    nf = 0

    for k in range(5):
        if not os.path.exists(CACHE % k):
            continue
        nf += 1
        with open(CACHE % k, "rb") as fh:
            preds, gts = pickle.load(fh)

        for stub, gl in gts.items():
            pl = [p for p in preds.get(stub, []) if p[1] >= args.conf]
            used = [False] * len(pl)
            for gc, gb in gl:
                h = gb[3] - gb[1]
                s = span_from_height(h)
                found = False
                best_j, best_v = -1, 0.0
                for j, (pc, _sc, pb) in enumerate(pl):
                    if used[j] or pc != gc:
                        continue
                    v = temporal_iou(pb, gb)
                    if v >= args.iou and v > best_v:
                        best_v, best_j = v, j
                if best_j >= 0:
                    used[best_j] = True
                    found = True

                tot_span[s] += 1
                hit_span[s] += int(found)
                if s == 1:
                    r = row_from_ycenter((gb[1] + gb[3]) / 2.0)
                    tot_row[r] += 1
                    hit_row[r] += int(found)

    print("folds %d   conf %.2f   temporal IoU>=%.2f\n" % (nf, args.conf, args.iou))

    # ---------------------------------------------------------------- TEST A
    print("=" * 70)
    print("A) FOCAL RECALL BY CHANNEL ROW  (row 0 = bottom, row 20 = top)")
    print("=" * 70)
    print("%-4s %-6s %8s %8s %8s  %s" % ("row", "chan", "events", "found", "recall", "position"))
    edge_h = edge_t = mid_h = mid_t = 0
    for r in range(NCH):
        if not tot_row[r]:
            continue
        pos = "EDGE" if r in (0, NCH - 1) else ""
        print("%-4d %-6s %8d %8d %8.3f  %s"
              % (r, B.STD_CHANNELS[r], tot_row[r], hit_row[r],
                 hit_row[r] / tot_row[r], pos))
        if r in (0, NCH - 1):
            edge_h += hit_row[r]; edge_t += tot_row[r]
        else:
            mid_h += hit_row[r]; mid_t += tot_row[r]
    print("-" * 70)
    if edge_t and mid_t:
        er, mr = edge_h / edge_t, mid_h / mid_t
        print("EDGE rows   (0, 20) : %6d events  recall %.3f" % (edge_t, er))
        print("MIDDLE rows (1..19) : %6d events  recall %.3f" % (mid_t, mr))
        print("difference          : %+.3f" % (er - mr))
        print()
        if er - mr > 0.05:
            print(">> H3 OCCLUSION is supported: edge rows do measurably better.")
            print("   Fix is CHANNEL SPACING (cheap re-render), not image size.")
        elif abs(er - mr) <= 0.05:
            print(">> H3 OCCLUSION is NOT supported: position barely matters.")
            print("   Neighbouring traces are not what hides focal events.")
        else:
            print(">> Edge rows do WORSE - occlusion is not the mechanism.")
    else:
        print("not enough edge-row events to test")

    # ---------------------------------------------------------------- TEST B
    print("\n" + "=" * 70)
    print("B) RECALL vs NUMBER OF CHANNELS SPANNED")
    print("=" * 70)
    print("%-8s %8s %10s %8s %9s" % ("spans", "events", "box height", "found", "recall"))
    for s in sorted(tot_span):
        if tot_span[s] < 50:
            continue
        h = (s - 1 + PAD) / (NCH + 1)
        print("%-8d %8d %9.3f %8d %9.3f"
              % (s, tot_span[s], h, hit_span[s], hit_span[s] / tot_span[s]))
    print()
    print("Read the SHAPE: a smooth rise from 1 to 19 points at EVIDENCE (H2,")
    print("unfixable). A jump once the box clears ~2-3 rows points at PIXELS (H1,")
    print("fixable by a bigger render).")


if __name__ == "__main__":
    main()
