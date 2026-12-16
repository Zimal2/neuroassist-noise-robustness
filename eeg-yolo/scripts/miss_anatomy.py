"""
ANATOMY OF THE MISS POOL - never-proposed vs under-ranked        (step 1)
=========================================================================
At conf 0.15 the model finds 0.519 of ground-truth boxes. At conf 0.02 it
finds 0.801. So most "missed" events ARE proposed - they are simply ranked
below the operating threshold. That distinction decides the next experiment:

  UNDER-RANKED  (a box exists at >=0.02, scored <0.15)
        -> the objectness/confidence head is mis-calibrated, or is being
           pushed down by false-background supervision. Fixable by loss
           weighting, negative-set surgery, or calibration. No new pixels.

  ASSIGNED-ELSEWHERE (a box scoring >=conf covers the event, but one-to-one
           matching gave it to a neighbouring GT)
        -> under-segmentation: one prediction spanning two annotated events.
           Neither a calibration nor a representation failure. Fixable only by
           splitting predictions, or it is an artefact of the annotation
           granularity itself.

  NEVER PROPOSED (no box at >=0.02 covers the event at all)
        -> the representation does not carry the event. Needs a rendering
           or montage change; calibration cannot recover it.

PROJECT_NOTES SS 6.2c already showed focal events are largely NOT proposed
(PZ 1,753 GT -> 327 predictions). SS 6.2f showed generalized events are 55%
of all misses. If generalized misses turn out to be mostly under-ranked and
focal misses mostly never-proposed, the two pools need different fixes and
should stop being discussed as one number.

FLOOR CAVEAT: the caches were inferred at conf 0.02 with NMS IoU 0.6 and
max_det 300 (conf_sweep_4s.py). "Never proposed" therefore means "not
proposed at >=0.02", not "not proposed at any score". This is a floor on the
never-proposed count, not an exact measure.

Matching reproduces diagnose_focal.py / conf_sweep_4s.py: temporal IoU >=0.3,
class-aware, greedy one-to-one by best IoU.

Reads:  conf_sweep_cache_fold{0..4}.pkl   (existing, untouched)
Writes: miss_anatomy_results.json, miss_anatomy.log
Usage:  python3 miss_anatomy.py
"""

import argparse
import collections
import json
import os
import pickle

NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
# 2026-11-28: switchable so the rebuilt (new data version) caches can be
# dissected without overwriting the old-data result.
CACHE = os.environ.get("EEG_CACHE_FMT", "conf_sweep_cache_fold%d.pkl")
OUT_JSON = os.environ.get("EEG_OUT_TAG", "miss_anatomy") + "_results.json"

FLOOR = 0.02          # the conf the caches were inferred at
BANDS = [("focal", 0.00, 0.20), ("mid", 0.20, 0.80), ("generalized", 0.80, 1.01)]


def temporal_iou(a, b):
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def band_of(h):
    for name, lo, hi in BANDS:
        if lo <= h < hi:
            return name
    return "generalized"


def match_one_to_one(gl, pl, iou_thr):
    """Greedy one-to-one, class-aware, best-IoU. Returns hit flags per GT."""
    used = [False] * len(pl)
    hits = []
    for gc, gb in gl:
        best_j, best_v = -1, 0.0
        for j, (pc, _s, pb) in enumerate(pl):
            if used[j] or pc != gc:
                continue
            v = temporal_iou(pb, gb)
            if v >= iou_thr and v > best_v:
                best_v, best_j = v, j
        if best_j >= 0:
            used[best_j] = True
        hits.append(best_j >= 0)
    return hits


def best_available_score(gc, gb, pl, iou_thr, class_aware=True):
    """Highest score among ALL proposals covering this GT (no one-to-one).
    Returns None when nothing covers it."""
    best = None
    for pc, s, pb in pl:
        if class_aware and pc != gc:
            continue
        if temporal_iou(pb, gb) >= iou_thr:
            if best is None or s > best:
                best = s
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.15,
                    help="operating threshold whose misses are dissected")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    # counters keyed by (band) and by (class)
    z = lambda: collections.Counter()
    tot, hit, under, never, elsew = z(), z(), z(), z(), z()
    ctot, chit, cunder, cnever, celsew = z(), z(), z(), z(), z()
    # how far below threshold the under-ranked ones sit
    score_hist = collections.Counter()
    under_scores = []
    folds_used = []

    for k in args.folds:
        if not os.path.exists(CACHE % k):
            print("fold %d: no cache, skipped" % k)
            continue
        folds_used.append(k)
        with open(CACHE % k, "rb") as fh:
            got = pickle.load(fh)
        if isinstance(got, tuple):
            preds, gts = got
        else:  # preds-only cache (eval_noneg_folds.py / rebuild): labels from the split
            import eval_noneg_folds as ef
            preds, gts = ef.infer("merged4s_cv%d" % k, "yolo_dataset_merged4s_clean_fold%d" % k, CACHE % k)
        print("fold %d: %d images" % (k, len(gts)), flush=True)

        for stub, gl in gts.items():
            if not gl:
                continue
            pall = preds.get(stub, [])
            pl = [p for p in pall if p[1] >= args.conf]
            hits = match_one_to_one(gl, pl, args.iou)

            for (gc, gb), h in zip(gl, hits):
                b = band_of(gb[3] - gb[1])
                cn = NAMES[gc] if gc < len(NAMES) else str(gc)
                tot[b] += 1
                ctot[cn] += 1
                if h:
                    hit[b] += 1
                    chit[cn] += 1
                    continue
                # a miss at args.conf - was anything proposed at the floor?
                s = best_available_score(gc, gb, pall, args.iou)
                if s is None:
                    never[b] += 1
                    cnever[cn] += 1
                elif s >= args.conf:
                    # a good-enough box covers it, but one-to-one matching
                    # handed that box to an adjacent GT: under-segmentation
                    elsew[b] += 1
                    celsew[cn] += 1
                else:
                    under[b] += 1
                    cunder[cn] += 1
                    under_scores.append(s)
                    score_hist[int(s * 100) // 2 * 2] += 1

    if not folds_used:
        print("no caches found - nothing to do")
        return

    def rate(a, b):
        return (a / b) if b else 0.0

    T = sum(tot.values())
    H = sum(hit.values())
    U = sum(under.values())
    N = sum(never.values())
    E = sum(elsew.values())

    lines = []
    p = lines.append
    p("=" * 78)
    p("MISS ANATOMY  -  folds %s   conf %.2f   temporal IoU >=%.2f   floor %.2f"
      % (folds_used, args.conf, args.iou, FLOOR))
    p("=" * 78)
    p("")
    p("%-14s %9s %9s %8s %8s %8s %8s" % ("band", "events", "found", "recall",
                                          "UNDER", "ELSEW", "NEVER"))
    p("-" * 78)
    for name, _lo, _hi in BANDS:
        if not tot[name]:
            continue
        p("%-14s %9d %9d %8.3f %8d %8d %8d"
          % (name, tot[name], hit[name], rate(hit[name], tot[name]),
             under[name], elsew[name], never[name]))
    p("-" * 78)
    p("%-14s %9d %9d %8.3f %8d %8d %8d"
      % ("TOTAL", T, H, rate(H, T), U, E, N))
    p("")
    p("Composition of the miss pool (%d missed boxes):" % (U + N))
    p("")
    p("%-14s %10s %10s %10s %10s %10s" % ("band", "missed", "under-rank",
                                          "elsewhere", "never", "never %"))
    p("-" * 78)
    for name, _lo, _hi in BANDS:
        m = under[name] + never[name] + elsew[name]
        if not m:
            continue
        p("%-14s %10d %10d %10d %10d %9.1f%%"
          % (name, m, under[name], elsew[name], never[name],
             100 * rate(never[name], m)))
    p("-" * 78)
    p("%-14s %10d %10d %10d %10d %9.1f%%"
      % ("TOTAL", U + N + E, U, E, N, 100 * rate(N, U + N + E)))
    p("")
    p("Per class:")
    p("%-14s %9s %8s %8s %8s %8s %9s" % ("class", "events", "recall",
                                          "UNDER", "ELSEW", "NEVER", "never %"))
    p("-" * 78)
    for cn in NAMES:
        if not ctot[cn]:
            continue
        m = cunder[cn] + cnever[cn] + celsew[cn]
        p("%-14s %9d %8.3f %8d %8d %8d %8.1f%%"
          % (cn, ctot[cn], rate(chit[cn], ctot[cn]), cunder[cn], celsew[cn],
             cnever[cn], 100 * rate(cnever[cn], m)))
    p("")
    p("Where the under-ranked boxes actually score (upper bound on what a")
    p("threshold / calibration fix can recover):")
    p("")
    p("%-14s %10s %9s" % ("score band", "boxes", "cum %"))
    p("-" * 40)
    cum = 0
    for lo in sorted(score_hist):
        cum += score_hist[lo]
        p("%-14s %10d %8.1f%%" % ("%.2f-%.2f" % (lo / 100.0, (lo + 2) / 100.0),
                                  score_hist[lo], 100 * rate(cum, U)))
    p("")
    M = U + N + E
    if M:
        p("READING - the %d missed boxes at conf %.2f split three ways:" % (M, args.conf))
        p("  %6d (%.1f%%) UNDER-RANKED  - proposed, scored below %.2f."
          % (U, 100 * rate(U, M), args.conf))
        p("                              Reachable by calibration / loss weighting.")
        p("  %6d (%.1f%%) ELSEWHERE     - a box scoring >=%.2f covers them, but it"
          % (E, 100 * rate(E, M), args.conf))
        p("                              was matched to an adjacent GT. Under-")
        p("                              segmentation, or annotation granularity.")
        p("  %6d (%.1f%%) NEVER PROPOSED- nothing at >=%.2f covers them at all."
          % (N, 100 * rate(N, M), FLOOR))
        p("                              Needs representation change, not tuning.")

    out = "\n".join(lines)
    print("\n" + out)
    with open(OUT_JSON.replace("_results.json", ".log"), "w") as fh:
        fh.write(out + "\n")

    json.dump({
        "config": {"conf": args.conf, "iou": args.iou, "floor": FLOOR,
                   "folds": folds_used, "bands": [list(b) for b in BANDS]},
        "by_band": {n: {"events": tot[n], "found": hit[n],
                        "recall": rate(hit[n], tot[n]),
                        "under_ranked": under[n], "assigned_elsewhere": elsew[n],
                        "never_proposed": never[n]}
                    for n, _l, _h in BANDS if tot[n]},
        "by_class": {c: {"events": ctot[c], "recall": rate(chit[c], ctot[c]),
                         "under_ranked": cunder[c], "assigned_elsewhere": celsew[c],
                         "never_proposed": cnever[c]}
                     for c in NAMES if ctot[c]},
        "totals": {"events": T, "found": H, "recall": rate(H, T),
                   "under_ranked": U, "assigned_elsewhere": E,
                   "never_proposed": N,
                   "under_share_of_misses": rate(U, U + N + E),
                   "elsewhere_share_of_misses": rate(E, U + N + E),
                   "never_share_of_misses": rate(N, U + N + E)},
        "under_ranked_score_hist": {str(k / 100.0): v
                                    for k, v in sorted(score_hist.items())},
    }, open(OUT_JSON, "w"), indent=1)
    print("\nwrote %s" % OUT_JSON)


if __name__ == "__main__":
    main()
