"""
IS THE FULL-VIEW METRIC CONTAMINATED?                            (audit)
========================================================================
The no-negatives arm gains +0.035 detection F1 on annotated recordings but
only +0.012 on the full test view. Two readings:

  (a) the gain is weak, and removing unchecked negatives mostly trades
      recall for false positives;
  (b) the gain is real, and the full view penalises the arm for firing on
      recordings nobody read, where a "false positive" is unfalsifiable.

Nothing here adjudicates a waveform - that needs a reader. What it CAN do is
test whether the extra firings look like the model's confirmed true positives
or like its confirmed false positives, using the arm's own behaviour on
annotated recordings as the reference distribution.

  If the extra detections on unchecked recordings resemble CONFIRMED TPs in
  score and box geometry, reading (b) is supported.
  If they resemble CONFIRMED FPs, reading (a) is supported.

That is a PROXY. It cannot prove an event is present. It can only say whether
the model is behaving there the way it behaves when it is right.

Also reports false detections per recording-hour, which the notes do not yet
carry and which is the deployment-facing number.

Reads existing caches only. Writes audit_fullview_results.json / .log.
"""

import collections
import json
import os
import pickle
import statistics

DSET = "yolo_dataset_merged4s_clean_fold4"
MANIFEST = "eeg_data/merged_manifest.json"
IOU_THR = 0.3

BASE = {"merged4s_cv4": "opt3_member_seed0.pkl",
        "merged4s_s101_cv4": "opt3_member_seed101.pkl",
        "merged4s_s202_cv4": "opt3_member_seed202.pkl"}
NON = {e: "eval_noneg_cache_%s.pkl" % e for e in
       ("merged4s_noneg_cv4", "merged4s_noneg_s101_cv4", "merged4s_noneg_s202_cv4")}


def temporal_iou(a, b):
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    u = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / u if u > 0 else 0.0


def load_gt(stub, lbl):
    p = os.path.join(lbl, stub + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    for line in open(p):
        t = line.split()
        if len(t) == 5:
            xc, yc, w, h = [float(x) for x in t[1:]]
            out.append((int(t[0]), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)))
    return out


def load_preds(cache):
    d = pickle.load(open(cache, "rb"))
    return d[0] if isinstance(d, tuple) else d


def band(h):
    return "focal" if h < 0.20 else ("mid" if h < 0.80 else "generalized")


def main():
    man = json.load(open(MANIFEST))
    ann_recs = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    dur = {r["rec_id"]: (r.get("duration_sec") or 0.0) for r in man["recordings"]}

    lbl = os.path.join(DSET, "labels", "test")
    img = os.path.join(DSET, "images", "test")
    stubs = [f[:-4] for f in os.listdir(img) if f.endswith(".jpg")]
    rec_of = {s: s[:s.rfind("_")] for s in stubs}
    gts = {s: load_gt(s, lbl) for s in stubs}

    ann_stubs = {s for s in stubs if rec_of[s] in ann_recs}
    unc_stubs = {s for s in stubs if rec_of[s] not in ann_recs}
    ann_hours = sum(dur.get(r, 0) for r in {rec_of[s] for s in ann_stubs}) / 3600.0
    unc_hours = sum(dur.get(r, 0) for r in {rec_of[s] for s in unc_stubs}) / 3600.0

    L = []
    p = L.append
    p("=" * 78)
    p("FULL-VIEW CONTAMINATION AUDIT - fold 4, 3 seeds per arm")
    p("=" * 78)
    p("")
    p("test split: %d windows" % len(stubs))
    p("  from annotated (reviewed) recordings : %6d windows, %5d recs, %6.1f h"
      % (len(ann_stubs), len({rec_of[s] for s in ann_stubs}), ann_hours))
    p("  from NEVER-READ recordings           : %6d windows, %5d recs, %6.1f h"
      % (len(unc_stubs), len({rec_of[s] for s in unc_stubs}), unc_hours))
    p("")
    p("Every ground-truth box lives in the annotated partition by construction,")
    p("so ANY detection on the never-read partition scores as a false positive")
    p("whether or not an event is present. That is what the full view measures.")

    res = {"partition": {"annotated_windows": len(ann_stubs),
                         "unchecked_windows": len(unc_stubs),
                         "annotated_hours": ann_hours,
                         "unchecked_hours": unc_hours}, "arms": {}}

    for conf in (0.15, 0.20):
        p("")
        p("=" * 78)
        p("AT CONF %.2f" % conf)
        p("=" * 78)
        p("")
        p("%-26s %9s %9s %9s | %11s %9s" %
          ("arm", "TP", "FP(ann)", "det F1", "det/hr(unc)", "n(unc)"))
        p("-" * 78)
        agg = {}
        for label, arms in (("baseline", BASE), ("no-neg", NON)):
            rows = []
            for exp, cache in arms.items():
                if not os.path.exists(cache):
                    continue
                preds = load_preds(cache)
                tp = npred = ngt = 0
                unc_n = 0
                tp_scores, fp_scores, unc_scores = [], [], []
                tp_band, fp_band, unc_band = collections.Counter(), collections.Counter(), collections.Counter()
                for s in stubs:
                    pl = [q for q in preds.get(s, []) if q[1] >= conf]
                    if s in unc_stubs:
                        unc_n += len(pl)
                        for _c, sc, b in pl:
                            unc_scores.append(sc)
                            unc_band[band(b[3] - b[1])] += 1
                        continue
                    gl = gts[s]
                    npred += len(pl)
                    ngt += len(gl)
                    used = [False] * len(pl)
                    for gc, gb in gl:
                        bj, bv = -1, 0.0
                        for j, (pc, _sc, pb) in enumerate(pl):
                            if used[j]:
                                continue
                            v = temporal_iou(pb, gb)
                            if v >= IOU_THR and v > bv:
                                bv, bj = v, j
                        if bj >= 0:
                            used[bj] = True
                            tp += 1
                    for j, (_c, sc, b) in enumerate(pl):
                        (tp_scores if used[j] else fp_scores).append(sc)
                        (tp_band if used[j] else fp_band)[band(b[3] - b[1])] += 1
                P = tp / npred if npred else 0
                R = tp / ngt if ngt else 0
                F = 2 * P * R / (P + R) if P + R else 0
                rows.append(dict(exp=exp, tp=tp, fp=npred - tp, F1=F,
                                 unc_n=unc_n, unc_per_hr=unc_n / unc_hours,
                                 tp_scores=tp_scores, fp_scores=fp_scores,
                                 unc_scores=unc_scores,
                                 tp_band=dict(tp_band), fp_band=dict(fp_band),
                                 unc_band=dict(unc_band)))
                p("%-26s %9d %9d %9.4f | %11.1f %9d"
                  % (exp, tp, npred - tp, F, unc_n / unc_hours, unc_n))
            agg[label] = rows
            if rows:
                p("%-26s %9.0f %9.0f %9.4f | %11.1f %9.0f"
                  % ("  " + label + " mean",
                     statistics.mean(r["tp"] for r in rows),
                     statistics.mean(r["fp"] for r in rows),
                     statistics.mean(r["F1"] for r in rows),
                     statistics.mean(r["unc_per_hr"] for r in rows),
                     statistics.mean(r["unc_n"] for r in rows)))

        # ---- the proxy test
        b_unc = statistics.mean(r["unc_n"] for r in agg["baseline"])
        n_unc = statistics.mean(r["unc_n"] for r in agg["no-neg"])
        p("")
        p("EXTRA firings on never-read recordings: %+.0f (%.0f -> %.0f, %+.0f%%)"
          % (n_unc - b_unc, b_unc, n_unc, 100 * (n_unc - b_unc) / b_unc))
        p("")
        p("DO THEY LOOK LIKE TRUE POSITIVES OR FALSE POSITIVES?")
        p("Reference distributions are the SAME ARM's behaviour on annotated")
        p("recordings, where the verdict is known.")
        p("")
        p("%-14s %10s %10s %10s %10s" %
          ("no-neg arm", "median", "mean", "%>=0.4", "n"))
        p("-" * 60)
        for key, lab in (("tp_scores", "confirmed TP"), ("fp_scores", "confirmed FP"),
                         ("unc_scores", "on unchecked")):
            allv = [v for r in agg["no-neg"] for v in r[key]]
            if not allv:
                continue
            p("%-14s %10.3f %10.3f %9.1f%% %10d"
              % (lab, statistics.median(allv), statistics.mean(allv),
                 100 * sum(1 for v in allv if v >= 0.4) / len(allv), len(allv)))
        p("")
        p("%-14s %12s %12s %12s" % ("", "focal", "mid", "generalized"))
        p("-" * 60)
        for key, lab in (("tp_band", "confirmed TP"), ("fp_band", "confirmed FP"),
                         ("unc_band", "on unchecked")):
            tot = collections.Counter()
            for r in agg["no-neg"]:
                tot.update(r[key])
            n = sum(tot.values()) or 1
            p("%-14s %11.1f%% %11.1f%% %11.1f%%"
              % (lab, 100 * tot["focal"] / n, 100 * tot["mid"] / n,
                 100 * tot["generalized"] / n))

        res["arms"]["conf_%.2f" % conf] = {
            lab: [{k: v for k, v in r.items() if not k.endswith("scores")}
                  for r in rows] for lab, rows in agg.items()}

    txt = "\n".join(L)
    print(txt)
    open("audit_fullview.log", "w").write(txt + "\n")
    json.dump(res, open("audit_fullview_results.json", "w"), indent=1)
    print("\nwrote audit_fullview_results.json and audit_fullview.log")


if __name__ == "__main__":
    main()
