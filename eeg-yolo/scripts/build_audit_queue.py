"""
BLIND AUDIT QUEUE - are the no-neg arm's extra firings real events?
===================================================================
audit_fullview.py found the no-neg arm fires 6.9 -> 15.7 detections/hour on
recordings nobody ever read (+127%), and that two metric-only proxies
DISAGREE about whether those are events:

    score    median 0.295 vs confirmed-TP 0.484, confirmed-FP 0.274  -> FP-like
    geometry 77.7% generalized vs TP 76.0%, FP 67.3%                 -> TP-like

No metric settles it. A reader must look. This builds the sample.

SAMPLING
  Cells: score band (0.15-0.25 / 0.25-0.40 / >=0.40)
       x focality  (focal / mid / generalized)
  drawn from detections UNIQUE to the no-neg arm, plus two control groups the
  reader also judges blind:
       baseline_only  - detections only the baseline makes
       shared         - detections both arms make
  Without the controls the audit measures the quality of no-neg's extra
  firings but cannot compare the two models' positive predictive value, so
  a "40% of extra firings are real" result would have nothing to sit against.

SEED CONSENSUS
  An arm "detects" a window only when >=2 of its 3 seeds fire there. A
  single-seed detection is within the run-to-run noise (sd 0.0101 detection
  F1) and would put seed variance into the reader's sample.

Output: audit_queue.csv, in the schema render_review_windows.py already uses,
so render_audit_windows.py can render it blind.
"""

import argparse
import collections
import csv
import json
import os
import pickle
import random

DSET = "yolo_dataset_merged4s_clean_fold4"
MANIFEST = "eeg_data/merged_manifest.json"
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
CONF = 0.15
WINDOW_SEC = 4.0

# 2026-11-28: new data version - the fold-4 caches written by eval_followups.py
# (old-host caches opt3_member_seed*.pkl / eval_noneg_cache_*.pkl were lost).
_C = "eval_foldcache_rebuild_%s.pkl"
BASE = [_C % "merged4s_cv4", _C % "merged4s_s101_cv4", _C % "merged4s_s202_cv4"]
NON = [_C % "merged4s_noneg_cv4", _C % "merged4s_noneg_s101_cv4", _C % "merged4s_noneg_s202_cv4"]

SCORE_BANDS = [("lo", 0.15, 0.25), ("mid", 0.25, 0.40), ("hi", 0.40, 1.01)]
BANDS = [("focal", 0.0, 0.20), ("mid", 0.20, 0.80), ("generalized", 0.80, 1.01)]


def load(c):
    d = pickle.load(open(c, "rb"))
    return d[0] if isinstance(d, tuple) else d


def band(h):
    for n, lo, hi in BANDS:
        if lo <= h < hi:
            return n
    return "generalized"


def sband(s):
    for n, lo, hi in SCORE_BANDS:
        if lo <= s < hi:
            return n
    return "hi"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-cell", type=int, default=8)
    ap.add_argument("--controls", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    man = json.load(open(MANIFEST))
    ann = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    img = os.path.join(DSET, "images", "test")
    stubs = [f[:-4] for f in os.listdir(img) if f.endswith(".jpg")]
    unchecked = [s for s in stubs if s[:s.rfind("_")] not in ann]
    print("unchecked test windows: %d" % len(unchecked))

    bp = [load(c) for c in BASE]
    np_ = [load(c) for c in NON]

    # per window: how many seeds of each arm fire, and the best no-neg box
    rows = []
    for s in unchecked:
        nb = sum(1 for p in bp if any(q[1] >= CONF for q in p.get(s, [])))
        nn = sum(1 for p in np_ if any(q[1] >= CONF for q in p.get(s, [])))
        if nb < 2 and nn < 2:
            continue
        kind = ("shared" if (nb >= 2 and nn >= 2)
                else ("noneg_only" if nn >= 2 else "baseline_only"))
        pool = np_ if nn >= 2 else bp
        best = None
        for p in pool:
            for q in p.get(s, []):
                if q[1] >= CONF and (best is None or q[1] > best[1]):
                    best = q
        if best is None:
            continue
        cls, sc, bx = best
        rec = s[:s.rfind("_")]
        tag = s[s.rfind("_") + 1:]
        if not tag.startswith("w"):
            continue                       # unchecked recs have grid windows only
        rows.append({"kind": kind, "score": round(sc, 3), "rec": rec, "stub": s,
                     "t0": float(int(tag[1:])) * WINDOW_SEC,
                     "cls": NAMES[cls] if cls < len(NAMES) else str(cls),
                     "sband": sband(sc), "fband": band(bx[3] - bx[1])})

    tally = collections.Counter(r["kind"] for r in rows)
    print("consensus detections on unchecked recordings: %s" % dict(tally))

    rng = random.Random(args.seed)
    picked = []
    # stratified over the 3x3 grid, no-neg-unique
    cells = collections.defaultdict(list)
    for r in rows:
        if r["kind"] == "noneg_only":
            cells[(r["sband"], r["fband"])].append(r)
    print("\n%-12s %-14s %8s %8s" % ("score band", "focality", "avail", "taken"))
    for sb, _l, _h in SCORE_BANDS:
        for fb, _a, _b in BANDS:
            c = cells.get((sb, fb), [])
            rng.shuffle(c)
            take = c[:args.per_cell]
            picked += take
            print("%-12s %-14s %8d %8d" % (sb, fb, len(c), len(take)))
    # controls
    for kind in ("baseline_only", "shared"):
        c = [r for r in rows if r["kind"] == kind]
        rng.shuffle(c)
        take = c[:args.controls]
        picked += take
        print("%-12s %-14s %8d %8d" % (kind, "(control)", len(c), len(take)))

    for r in picked:
        r["note"] = "unchecked recording; %s; score %s; %s" % (
            r["kind"], r["score"], r["fband"])

    # Cell POPULATIONS, not just the sample. The nine cells are sampled evenly
    # but their populations differ by up to 85x, so the raw event rate over the
    # 72 sampled windows is NOT the prevalence among all no-neg-only firings.
    # analyze_audit.py reweights by these counts.
    pops = {"%s|%s" % (sb, fb): len(cells.get((sb, fb), []))
            for sb, _l, _h in SCORE_BANDS for fb, _a, _b in BANDS}
    pops["_totals"] = dict(collections.Counter(r["kind"] for r in rows))
    json.dump(pops, open("audit_queue_cells.json", "w"), indent=1)

    with open("audit_queue.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "score", "rec", "stub", "t0",
                                           "cls", "note"], extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    print("\nwrote audit_queue.csv with %d windows (%s)"
          % (len(picked), dict(collections.Counter(r["kind"] for r in picked))))


if __name__ == "__main__":
    main()
