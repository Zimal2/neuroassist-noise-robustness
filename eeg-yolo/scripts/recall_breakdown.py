"""
WHERE DOES RECALL GO? - per-recording breakdown, new data version  (2026-11-28)
==============================================================================
Companion to miss_anatomy.py (which splits misses into under-ranked / assigned
elsewhere / never proposed). This one asks WHICH recordings the misses sit in.

Matching = the main event-level metric: class-agnostic, one-to-one, temporal
IoU >= 0.30, conf 0.15, annotated test recordings, all 5 folds pooled.

Breakdowns
  * by source         NMT-Events (old campaign CSV) vs NMT-4K
  * by site/year      rec_id prefix (mh_2019, mh_2020, ffh_2023, ...)
  * midnight-crossing recordings whose CSV clock passes 00:00. In the OLD
                      release these lost all events (the midnight bug); the
                      corrected release brings them back, so they are a
                      direct, identifiable sample of "newly usable" data.
  * concentration     how much of the miss pool sits in the worst recordings
  * events/recording  dense vs sparse annotation

LIMITATION: the old lists of the 244 clipped recordings (list_clipped_244.csv)
were lost with the old host, and the corrected release leaves no trace of them,
so "formerly clipped" cannot be isolated. Midnight-crossing can.
Writes recall_breakdown.log / .json.
"""
import collections
import csv
import json
import pickle

import eval_noneg_folds as ef
import fold_metrics as F


def hms(t):
    p = [float(x) for x in t.strip().split(":")[:3]]
    return p[0] * 3600 + p[1] * 60 + p[2]


def crosses_midnight(path):
    try:
        rows = list(csv.DictReader(open(path, encoding="utf-8", errors="ignore")))
        fs = hms(rows[0]["File Start"])
        return any(hms(r["Start time"]) < fs - 60 for r in rows if r.get("Start time"))
    except Exception:
        return False


def main():
    man = json.load(open("eeg_data/merged_manifest.json"))
    R = {r["rec_id"]: r for r in man["recordings"]}
    ann = {k for k, r in R.items() if r["csv"]}
    per = collections.defaultdict(lambda: [0, 0, 0])   # rec -> [gt, found, n_pred]
    for k in range(5):
        preds = pickle.load(open("eval_foldcache_rebuild_merged4s_cv%d.pkl" % k, "rb"))
        if isinstance(preds, tuple):
            preds = preds[0]
        _, gts = ef.infer("merged4s_cv%d" % k, "yolo_dataset_merged4s_clean_fold%d" % k,
                          "eval_foldcache_rebuild_merged4s_cv%d.pkl" % k)
        for s, gl in gts.items():
            rec = s[:s.rfind("_")]
            if rec not in ann:
                continue
            pl = [p for p in preds.get(s, []) if p[1] >= F.CONF_EVENT]
            per[rec][0] += len(gl)
            per[rec][1] += len(F.match(pl, gl, F.IOU, False))
            per[rec][2] += len(pl)

    lines = []
    p = lambda s="": (print(s, flush=True), lines.append(s))
    out = {}

    def table(title, keyf):
        g = collections.defaultdict(lambda: [0, 0, 0, 0])
        for rec, (n, f, npred) in per.items():
            x = g[keyf(rec)]
            x[0] += 1; x[1] += n; x[2] += f; x[3] += npred
        p("")
        p(title)
        p("%-28s %6s %8s %8s %7s %7s %7s" % ("group", "recs", "events", "found", "recall", "prec", "F1"))
        rows = {}
        for key in sorted(g, key=lambda q: -g[q][1]):
            nr, n, f, npred = g[key]
            P, Rr, F1 = F.prf(f, npred, n)
            rows[str(key)] = dict(recs=nr, events=n, found=f, recall=Rr, precision=P, F1=F1)
            p("%-28s %6d %8d %8d %7.3f %7.3f %7.3f" % (key, nr, n, f, Rr, P, F1))
        out[title] = rows

    table("BY SOURCE", lambda r: R[r]["csv_source"])
    table("BY SITE / YEAR", lambda r: "_".join(r.split("_")[:2]) if r.count("_") >= 2 else "nmt-events")
    mid = {r for r in per if R[r]["csv_source"] == "nmt4k" and crosses_midnight(R[r]["csv"])}
    table("MIDNIGHT-CROSSING (events lost in the OLD release)", lambda r: "crosses midnight" if r in mid else "other")

    def dens(r):
        n = per[r][0]
        return "1-20 events" if n <= 20 else ("21-100" if n <= 100 else ("101-400" if n <= 400 else ">400"))
    table("BY ANNOTATION DENSITY (test boxes per recording)", dens)

    miss = sorted(((n - f, r) for r, (n, f, _np) in per.items()), reverse=True)
    tot = sum(m for m, _ in miss)
    p("")
    p("CONCENTRATION of the %d missed events over %d annotated test recordings" % (tot, len(miss)))
    cum = 0
    conc = {}
    for i, (m, r) in enumerate(miss, 1):
        cum += m
        for frac in (0.01, 0.05, 0.10, 0.25):
            if i == max(1, int(round(frac * len(miss)))):
                conc[frac] = cum / tot
                p("  worst %4.0f%% of recordings (%4d) hold %5.1f%% of misses" % (100 * frac, i, 100 * cum / tot))
    p("  worst 10 recordings: " + ", ".join("%s (%d/%d missed)" % (r, m, per[r][0]) for m, r in miss[:10]))
    zero = [r for r, (n, f, _np) in per.items() if n >= 10 and f == 0]
    p("  recordings with >=10 events and NOTHING found: %d (%d events)" % (len(zero), sum(per[r][0] for r in zero)))
    out["concentration"] = {"total_missed": tot, "share_in_worst": conc,
                            "worst10": [(r, m, per[r][0]) for m, r in miss[:10]],
                            "zero_found_recs": zero}
    json.dump(out, open("recall_breakdown.json", "w"), indent=1)
    open("recall_breakdown.log", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
