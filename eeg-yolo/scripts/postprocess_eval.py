"""
POST-PROCESSING ON SAVED PREDICTIONS - no retraining               (2026-11-29)
==============================================================================
Rules, all applied after inference (conf floor 0.02, NMS 0.6):
  dur    drop boxes shorter than d seconds              d in {0, .1, .2, .3, .5}
  merge  fuse same-class boxes in a window whose gap is < g s (union, max conf)
                                                        g in {off, .1, .25, .5}
  gate   RECORDING GATE: keep a recording's detections only if the recording
         looks abnormal from its OTHER windows (max conf over the rest of the
         recording's test windows >= tau). A whole recording is available at
         deployment, so this is legitimate; leave-one-window-out keeps a window
         from vouching for itself.                      tau in {off, .3, .4, .5, .6}
Nested 5-fold: parameters chosen on 4 folds (best annotated event F1), scored on
the 5th; reported pooled. Also reports never-read firing (det/hour) and
window F1, because a rule that buys event F1 with firing is not a win.
Writes postprocess_eval.log / .json.
"""
import itertools
import json
import pickle
from collections import defaultdict

import eval_noneg_folds as ef
import fold_metrics as F

import os
ARMS = {"baseline": "merged4s_cv%d", "no-neg": "merged4s_noneg_cv%d"}
# 2026-12-01: EEG_PP_ARMS="hneg" / "hneg,hneg2" scores those arms only, own output files
if os.environ.get("EEG_PP_ARMS"):
    ARMS = {a: "merged4s_%s_cv%%d" % a for a in os.environ["EEG_PP_ARMS"].split(",")}
TAG = ("_" + os.environ["EEG_PP_ARMS"].replace(",", "_")) if os.environ.get("EEG_PP_ARMS") else ""
DUR = (0.0, 0.1, 0.2, 0.3, 0.5)
GAP = (None, 0.1, 0.25, 0.5)
TAU = (None, 0.3, 0.4, 0.5, 0.6)


def merge(bx, g):
    out = []
    for c in {b[0] for b in bx}:
        cb = sorted([b for b in bx if b[0] == c], key=lambda b: b[2][0])
        cur = None
        for b in cb:
            if cur and b[2][0] - cur[2][2] < g:
                x = cur[2]
                nb = (min(x[0], b[2][0]), min(x[1], b[2][1]), max(x[2], b[2][2]), max(x[3], b[2][3]))
                cur = (c, max(cur[1], b[1]), nb)
            else:
                if cur:
                    out.append(cur)
                cur = b
        if cur:
            out.append(cur)
    return out


def apply(preds, rec_max2, d, g, tau):
    out = {}
    for s, bx in preds.items():
        bx = [b for b in bx if (b[2][2] - b[2][0]) * 4.0 >= d]
        if g is not None:
            bx = merge(bx, g / 4.0)
        if tau is not None:
            rid = s[:s.rfind("_")]
            m1, m2, top = rec_max2[rid]
            own = max([b[1] for b in preds[s]], default=0.0)
            other = m2 if (own >= m1 and top == s) else m1
            if other < tau:
                bx = []
        out[s] = bx
    return out


def main():
    man = json.load(open("eeg_data/merged_manifest.json"))
    ann = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    res = {}
    for arm, pat in ARMS.items():
        data = {}
        for k in range(5):
            e = pat % k
            preds, gts = ef.infer(e, "yolo_dataset_merged4s_clean_fold%d" % k, "eval_foldcache_rebuild_%s.pkl" % e)
            rm = defaultdict(lambda: [0.0, 0.0, None])
            for s, bx in preds.items():
                m = max([b[1] for b in bx], default=0.0)
                r = rm[s[:s.rfind("_")]]
                if m > r[0]:
                    r[1], r[0], r[2] = r[0], m, s
                elif m > r[1]:
                    r[1] = m
            data[k] = (preds, gts, dict(rm))
        grid = list(itertools.product(DUR, GAP, TAU))
        score = {}
        for k in range(5):
            preds, gts, rm = data[k]
            keep = [s for s in gts if s[:s.rfind("_")] in ann]
            unread = [s for s in gts if s[:s.rfind("_")] not in ann]
            for prm in grid:
                pp = apply(preds, rm, *prm)
                ev = F.event_metrics(pp, gts, keep, F.CONF_EVENT, F.IOU)
                wn = F.window_metrics(pp, gts, keep, F.CONF_WIN)
                nd = sum(1 for s in unread for b in pp.get(s, []) if b[1] >= F.CONF_EVENT)
                score[(k, prm)] = dict(tp=ev["tp"], npred=ev["n_pred"], ngt=ev["n_gt"], F1=ev["F1"], win=wn["F1"],
                                       nd=nd, nu=len(unread))
        def pooled(ks, prm):
            tp = sum(score[(k, prm)]["tp"] for k in ks); npd = sum(score[(k, prm)]["npred"] for k in ks)
            ng = sum(score[(k, prm)]["ngt"] for k in ks)
            return F.prf(tp, npd, ng)[2]
        chosen, nested = {}, []
        for k in range(5):
            others = [j for j in range(5) if j != k]
            best = max(grid, key=lambda prm: pooled(others, prm))
            chosen[k] = best
            nested.append(score[(k, best)])
        base = [score[(k, (0.0, None, None))] for k in range(5)]
        def summ(rows):
            tp = sum(r["tp"] for r in rows); npd = sum(r["npred"] for r in rows); ng = sum(r["ngt"] for r in rows)
            return {"event_F1_pooled": F.prf(tp, npd, ng)[2], "event_F1_mean": sum(r["F1"] for r in rows) / 5,
                    "window_F1_mean": sum(r["win"] for r in rows) / 5,
                    "unread_det_per_hour": sum(r["nd"] for r in rows) / (sum(r["nu"] for r in rows) * 4 / 3600)}
        b, n = summ(base), summ(nested)
        p("=" * 78)
        p("POST-PROCESSING - %s  (nested 5-fold: rule picked on 4 folds, scored on the 5th)" % arm)
        p("=" * 78)
        p("chosen per fold (dur s, merge gap s, gate tau): " + "  ".join("f%d %s" % (k, chosen[k]) for k in range(5)))
        p("%-28s %10s %10s %+9s" % ("", "no rule", "with rule", "delta"))
        for key, lab in (("event_F1_mean", "event F1 (mean of folds)"), ("window_F1_mean", "window F1 (mean)"),
                         ("unread_det_per_hour", "never-read det/hour")):
            p("%-28s %10.4f %10.4f %+9.4f" % (lab, b[key], n[key], n[key] - b[key]))
        # each rule on its own, pooled over all folds (descriptive)
        p("single rules (all folds pooled, descriptive):")
        for prm in [(d, None, None) for d in DUR[1:]] + [(0.0, g, None) for g in GAP[1:]] + [(0.0, None, t) for t in TAU[1:]]:
            rows = [score[(k, prm)] for k in range(5)]
            s_ = summ(rows)
            p("   dur %.1f gap %-4s tau %-4s -> event F1 %.4f (%+.4f)  window F1 %.4f  never-read %.1f/h"
              % (prm[0], prm[1], prm[2], s_["event_F1_mean"], s_["event_F1_mean"] - b["event_F1_mean"],
                 s_["window_F1_mean"], s_["unread_det_per_hour"]))
        res[arm] = {"chosen": {str(k): v for k, v in chosen.items()}, "no_rule": b, "nested": n}
    json.dump(res, open("postprocess_eval%s.json" % TAG, "w"), indent=1, default=str)
    open("postprocess_eval%s.log" % TAG, "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
