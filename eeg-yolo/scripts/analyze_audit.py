"""
ANALYSE THE BLIND AUDIT                                  (run after review)
===========================================================================
Reads audit_windows/REVIEW_SHEET.csv (reader) + KEY_analyst_only.csv (hidden
group) and answers: are the no-neg arm's extra firings on never-read
recordings real events?

THE ANSWER IS NOT ONE PERCENTAGE. Three outcomes with different meanings:

  1. definite / probable, in-taxonomy   -> supports no-neg. The detector is
                                           recovering suppressed events.
  2. other_pathology                    -> the detector is clinically
                                           responsive, but the 3-class scheme
                                           scores it as a false positive.
                                           A SCOPE problem, not a model error.
  3. artifact / no                      -> genuine false-alarm cost.

WEIGHTING. The nine score x focality cells are sampled 8 each but their
populations run 10 to 855 (audit_queue_cells.json). The unweighted rate over
72 windows is a balanced diagnostic, NOT a prevalence estimate. Both are
reported and clearly labelled; the weighted one is the estimate for "what
fraction of the 2,065 extra firings are real".

INTERVALS. Windows from one recording are not independent - one noisy
recording can supply many. Bootstrap resamples RECORDINGS, not windows.

Usage:  python3 analyze_audit.py
"""

import collections
import csv
import json
import math
import os
import pickle
import random
import statistics

OUT = "audit_windows"
CELLS = "audit_queue_cells.json"
NON = ["eval_noneg_cache_merged4s_noneg_cv4.pkl",
       "eval_noneg_cache_merged4s_noneg_s101_cv4.pkl",
       "eval_noneg_cache_merged4s_noneg_s202_cv4.pkl"]
STD = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2', 'F7',
       'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'PZ', 'CZ', 'A1', 'A2']
NCH, WINDOW_SEC, CONF = 21, 4.0, 0.15
VISIBLE = set(STD[:19])
POSITIVE = {"definite", "probable"}
N_BOOT = 2000


def rows_of_box(y1, y2):
    """Box y-extent -> channel names. Row i centre = 1-(i+1)/(NCH+1),
    row 0 at the BOTTOM of the image (diagnose_focal.py)."""
    tol = 0.5 / (NCH + 1)
    out = []
    for i in range(NCH):
        c = 1.0 - (i + 1) / (NCH + 1)
        if y1 - tol <= c <= y2 + tol:
            out.append(STD[i])
    return set(out)


def parse_channels(txt):
    t = (txt or "").strip().lower()
    if not t:
        return set()
    if t in ("all", "all channels", "generalized", "global"):
        return set(VISIBLE)
    out = set()
    for p in t.replace(";", ",").replace("/", ",").split(","):
        n = p.strip().upper()
        if n in VISIBLE:
            out.add(n)
    return out


def jacc(a, b):
    return len(a & b) / len(a | b) if (a or b) else 0.0


def tiou(a1, a2, b1, b2):
    i = max(0.0, min(a2, b2) - max(a1, b1))
    u = (a2 - a1) + (b2 - b1) - i
    return i / u if u > 0 else 0.0


def boot_ci(vals, groups, stat, n=N_BOOT, seed=0):
    """Cluster bootstrap over `groups` (recording ids)."""
    if not vals:
        return (float("nan"),) * 2
    by = collections.defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    keys = list(by)
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        samp = []
        for _ in keys:
            samp += by[keys[rng.randrange(len(keys))]]
        if samp:
            out.append(stat(samp))
    out.sort()
    if not out:
        return (float("nan"),) * 2
    return out[int(0.025 * len(out))], out[int(0.975 * len(out))]


def main():
    sheet_p = os.path.join(OUT, "REVIEW_SHEET.csv")
    key_p = os.path.join(OUT, "KEY_analyst_only.csv")
    sheet = {r["review_id"]: r for r in csv.DictReader(open(sheet_p))}
    key = {r["review_id"]: r for r in csv.DictReader(open(key_p))}
    done = {k: v for k, v in sheet.items() if (v.get("event_present") or "").strip()}
    print("review sheet: %d rows, %d filled in" % (len(sheet), len(done)))
    if not done:
        print("\nNothing to analyse yet - the reader has not filled in "
              "event_present.\nRun this again once audit_windows/REVIEW_SHEET.csv "
              "is returned.")
        return
    if len(done) < len(sheet):
        print("  (partial - analysing the %d completed rows only)" % len(done))

    cells = json.load(open(CELLS))
    preds = [pickle.load(open(c, "rb")) for c in NON]
    preds = [p[0] if isinstance(p, tuple) else p for p in preds]

    recs = []
    for rid, s in done.items():
        k = key[rid]
        v = (s["event_present"] or "").strip().lower()
        note = k.get("note", "")
        sb = fb = "?"
        if "score" in note:
            parts = [x.strip() for x in note.split(";")]
            fb = parts[-1] if parts else "?"
        recs.append({"rid": rid, "verdict": v, "kind": k["kind"], "rec": k["rec"],
                     "stub": k["stub"], "t0": float(k["t0"]),
                     "score": float(k["model_score"]), "fband": fb,
                     "sheet": s})

    def sb_of(x):
        return "lo" if x < 0.25 else ("mid" if x < 0.40 else "hi")

    L = []
    p = L.append
    p("=" * 78)
    p("BLIND AUDIT RESULTS - %d windows adjudicated" % len(recs))
    p("=" * 78)

    # ---------------------------------------------------------------- 1
    p("")
    p("1. VERDICT BY HIDDEN GROUP")
    p("-" * 78)
    p("%-16s %6s %9s %9s %9s %9s %9s" % ("group", "n", "definite", "probable",
                                          "no", "artifact", "other/unc"))
    for kind in ("noneg_only", "shared", "baseline_only"):
        g = [r for r in recs if r["kind"] == kind]
        if not g:
            continue
        c = collections.Counter(r["verdict"] for r in g)
        p("%-16s %6d %9d %9d %9d %9d %9d"
          % (kind, len(g), c["definite"], c["probable"], c["no"], c["artifact"],
             c["other_pathology"] + c["uncertain"]))
    p("")
    p("%-16s %6s %14s %14s" % ("group", "n", "def+prob", "definite only"))
    for kind in ("noneg_only", "shared", "baseline_only"):
        g = [r for r in recs if r["kind"] == kind]
        if not g:
            continue
        v = [1.0 if r["verdict"] in POSITIVE else 0.0 for r in g]
        d = [1.0 if r["verdict"] == "definite" else 0.0 for r in g]
        gr = [r["rec"] for r in g]
        lo, hi = boot_ci(v, gr, statistics.mean)
        lo2, hi2 = boot_ci(d, gr, statistics.mean)
        p("%-16s %6d  %.3f [%.2f-%.2f]  %.3f [%.2f-%.2f]"
          % (kind, len(g), statistics.mean(v), lo, hi,
             statistics.mean(d), lo2, hi2))
    p("  intervals: 95% cluster bootstrap over RECORDINGS, %d resamples" % N_BOOT)

    # ---------------------------------------------------------------- 2
    p("")
    p("2. NO-NEG-ONLY, BY CELL  (unweighted = balanced diagnostic)")
    p("-" * 78)
    p("%-8s %-14s %6s %9s %10s %12s" % ("score", "focality", "n", "def+prob",
                                         "rate", "population"))
    num = den = 0.0
    for sb in ("lo", "mid", "hi"):
        for fb in ("focal", "mid", "generalized"):
            g = [r for r in recs if r["kind"] == "noneg_only"
                 and sb_of(r["score"]) == sb and r["fband"] == fb]
            pop = cells.get("%s|%s" % (sb, fb), 0)
            if not g:
                p("%-8s %-14s %6d %9s %10s %12d" % (sb, fb, 0, "-", "-", pop))
                continue
            k = sum(1 for r in g if r["verdict"] in POSITIVE)
            rate = k / len(g)
            num += pop * rate
            den += pop
            p("%-8s %-14s %6d %9d %10.3f %12d" % (sb, fb, len(g), k, rate, pop))
    g_all = [r for r in recs if r["kind"] == "noneg_only"]
    if g_all:
        unw = sum(1 for r in g_all if r["verdict"] in POSITIVE) / len(g_all)
        p("-" * 78)
        p("UNWEIGHTED rate over sampled no-neg-only windows : %.3f" % unw)
        if den:
            p("POPULATION-WEIGHTED estimate (the prevalence)    : %.3f" % (num / den))
            p("  -> of ~%d extra firings, ~%.0f are definite/probable events"
              % (cells["_totals"]["noneg_only"],
                 (num / den) * cells["_totals"]["noneg_only"]))
        p("")
        p("The two differ because cells are sampled evenly but sized 10-855.")
        p("Quote the weighted one as prevalence; the unweighted one only as")
        p("'how the model behaves across the range'.")

    # ---------------------------------------------------------------- 3
    p("")
    p("3. THE THREE OUTCOMES - no-neg-only")
    p("-" * 78)
    if g_all:
        c = collections.Counter(r["verdict"] for r in g_all)
        n = len(g_all)
        p("  supports no-neg   (definite+probable) : %3d  %5.1f%%"
          % (c["definite"] + c["probable"], 100 * (c["definite"] + c["probable"]) / n))
        p("  scope problem     (other_pathology)   : %3d  %5.1f%%"
          % (c["other_pathology"], 100 * c["other_pathology"] / n))
        p("  real false alarm  (artifact + no)     : %3d  %5.1f%%"
          % (c["artifact"] + c["no"], 100 * (c["artifact"] + c["no"]) / n))
        p("  unresolved        (uncertain)         : %3d  %5.1f%%"
          % (c["uncertain"], 100 * c["uncertain"] / n))

    # ---------------------------------------------------------------- 4
    p("")
    p("4. LOCALISATION - reader's own extent vs the model's box")
    p("-" * 78)
    p("%-16s %6s %12s %12s %12s" % ("group", "n", "temporal IoU", "chan Jaccard",
                                     "2-D IoU"))
    for kind in ("noneg_only", "shared", "baseline_only"):
        g = [r for r in recs if r["kind"] == kind and r["verdict"] in POSITIVE]
        ti, cj, di = [], [], []
        for r in g:
            sh = r["sheet"]
            try:
                on, off = float(sh["onset_sec"]), float(sh["offset_sec"])
            except (ValueError, KeyError, TypeError):
                continue
            rch = parse_channels(sh.get("channels", ""))
            best = None
            for pr in preds:
                for q in pr.get(r["stub"], []):
                    if q[1] >= CONF and (best is None or q[1] > best[1]):
                        best = q
            if best is None:
                continue
            _c, _s, b = best
            m_on, m_off = r["t0"] + b[0] * WINDOW_SEC, r["t0"] + b[2] * WINDOW_SEC
            mch = rows_of_box(b[1], b[3]) & VISIBLE
            t = tiou(on, off, m_on, m_off)
            j = jacc(rch, mch) if rch else float("nan")
            ti.append(t)
            if not math.isnan(j):
                cj.append(j)
                di.append(t * j)      # separable proxy for 2-D IoU
        if ti:
            p("%-16s %6d %12.3f %12s %12s"
              % (kind, len(ti), statistics.mean(ti),
                 "%.3f" % statistics.mean(cj) if cj else "-",
                 "%.3f" % statistics.mean(di) if di else "-"))
    p("")
    p("  2-D IoU here is temporal x channel (separable), not pixel IoU - the")
    p("  reader gives a channel SET, not a contiguous band, so the product is")
    p("  the faithful combination.")
    p("  Computed on definite/probable rows only: extent is meaningless where")
    p("  the reader says no event is present.")

    txt = "\n".join(L)
    print("\n" + txt)
    open("audit_results.log", "w").write(txt + "\n")
    json.dump({"n_adjudicated": len(recs),
               "by_group": {k: dict(collections.Counter(
                   r["verdict"] for r in recs if r["kind"] == k))
                   for k in ("noneg_only", "shared", "baseline_only")},
               "weighted_prevalence": (num / den) if den else None,
               "unweighted_rate": unw if g_all else None},
              open("audit_results.json", "w"), indent=1)
    print("\nwrote audit_results.log and audit_results.json")


if __name__ == "__main__":
    main()
