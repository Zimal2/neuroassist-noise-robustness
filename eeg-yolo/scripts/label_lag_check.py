"""
ARE SOME RECORDINGS' LABELS STILL SHIFTED IN TIME?                 (2026-11-28)
==============================================================================
recall_breakdown.py found mh_2019 recordings at recall 0.33 / precision 0.60
while every other site sits at 0.50-0.70. Both documented broken examples of
the OLD release (clipped mh_2019_0002062, midnight mh_2019_0000045) are 2019
files, and the corrected release "fixed" the clipped one by keeping an EDF of
180 s with a CSV that now fits it - so either the labels were properly
re-aligned, or out-of-range events were simply dropped and the rest are still
offset by an unknown amount.

Test: slide each recording's CSV events against the model's detections.
  agree(L) = share of detections (conf >= 0.15, grid windows) overlapping a CSV
             event shifted by L seconds,  L = -120 .. +120 s, step 2 s.
If labels are aligned, agree peaks at L ~ 0. A recording whose agreement at
some |L| >= 6 s is >= 1.5x the L=0 value (and >= 0.3 absolute) is flagged as
"looks shifted". The model is the probe, so this is evidence, not proof - it is
what to show a neurologist, alongside the EDF.

All 5 test folds pooled (each recording is in exactly one test fold).
Writes label_lag_check.log / .json.
"""
import collections
import csv
import json

import eval_noneg_folds as ef

LAGS = list(range(-120, 122, 2))


def hms(t):
    p = [float(x) for x in t.strip().split(":")[:3]]
    return p[0] * 3600 + p[1] * 60 + p[2]


def csv_events(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8", errors="ignore")))
    fs = hms(rows[0]["File Start"])
    ev = []
    for r in rows:
        try:
            a, b = hms(r["Start time"]) - fs, hms(r["End time"]) - fs
        except Exception:
            continue
        if b > a:
            ev.append((a, b))
    return ev


def agree(dets, ev, L):
    if not dets:
        return 0.0
    hit = 0
    for a, b in dets:
        if any(a < e1 + L and b > e0 + L for e0, e1 in ev):
            hit += 1
    return hit / len(dets)


def main():
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    W = {w["stub"]: w for w in json.load(open("eeg_data/merged_annotations4s_clean.json"))["windows"]}
    dets = collections.defaultdict(list)
    for k in range(5):
        c = "eval_foldcache_rebuild_merged4s_cv%d.pkl" % k
        preds, gts = ef.infer("merged4s_cv%d" % k, "yolo_dataset_merged4s_clean_fold%d" % k, c)
        for s in gts:
            w = W.get(s)
            if not w or w["event_centred"] or not man[w["rec_id"]]["csv"]:
                continue
            for _c, sc, bx in preds.get(s, []):
                if sc >= 0.15:
                    dets[w["rec_id"]].append((w["t0"] + 4 * bx[0], w["t0"] + 4 * bx[2]))

    rows = []
    for rec, d in dets.items():
        if len(d) < 10:
            continue
        try:
            ev = csv_events(man[rec]["csv"])
        except Exception:
            continue
        if not ev:
            continue
        curve = {L: agree(d, ev, L) for L in LAGS}
        a0 = curve[0]
        bestL = max(LAGS, key=lambda L: (curve[L], -abs(L)))
        flag = abs(bestL) >= 6 and curve[bestL] >= 0.3 and curve[bestL] >= 1.5 * max(a0, 1e-9)
        rows.append(dict(rec=rec, site="_".join(rec.split("_")[:2]) if rec.count("_") >= 2 else "nmt-events",
                         n_det=len(d), agree0=a0, bestL=bestL, agree_best=curve[bestL], shifted=flag))

    lines = []
    p = lambda s="": (print(s, flush=True), lines.append(s))
    p("LABEL LAG CHECK - annotated test recordings with >=10 detections: %d" % len(rows))
    p("%-12s %6s %10s %12s %10s" % ("site", "recs", "agree@0", "look shifted", "share"))
    g = collections.defaultdict(list)
    for r in rows:
        g[r["site"]].append(r)
    for site in sorted(g, key=lambda s: -len(g[s])):
        v = g[site]
        ns = sum(r["shifted"] for r in v)
        p("%-12s %6d %10.3f %12d %9.1f%%" % (site, len(v), sum(r["agree0"] for r in v) / len(v), ns, 100 * ns / len(v)))
    sh = sorted([r for r in rows if r["shifted"]], key=lambda r: -(r["agree_best"] - r["agree0"]))
    p("")
    p("flagged recordings (top 25 by gain): rec, detections, agree@0 -> agree@best (lag s)")
    for r in sh[:25]:
        p("  %-20s %5d   %.2f -> %.2f  (%+d s)" % (r["rec"], r["n_det"], r["agree0"], r["agree_best"], r["bestL"]))
    json.dump(rows, open("label_lag_check.json", "w"), indent=1)
    open("label_lag_check.log", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
