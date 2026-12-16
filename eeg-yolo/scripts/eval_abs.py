"""
ABSOLUTE AMPLITUDE vs HNEG - recall-first report                   (2026-12-02)
==============================================================================
  --seeds  fold 4, 3 seeds: hneg vs abshneg (screen)
  --folds  5 folds, seed 0: baseline, hneg, abshneg
Each arm is scored on ITS OWN rendering of the identical test windows (abshneg on
eeg_images_merged4s_abs). Reported (user rule: a missed event is worse than a
false box):
  recall, missed events, recall @ conf 0.05, NEVER-PROPOSED share per class
  (no box of any class at conf >= 0.02 with tIoU >= 0.30), event / window F1
  overall and per group, false alarms per hour on NMT-4K normal recordings only,
  recall at the SAME false-alarm rate as hneg, recording AUROC.
SCREEN RULE (--seeds, decides whether the 5-fold run is worth 11 GPU hours):
  continue if abshneg beats hneg by >= +0.010 recall at equal false alarms OR
  >= +0.010 event F1, and does not lose recall at conf 0.15 by more than 0.005.
Writes eval_abs_<mode>.log / .json.
"""
import argparse
import json
import statistics

import eval_hneg as EH
import eval_noneg_folds as ef
import fold_metrics as F
import recording_level as RL

SEEDS = {"hneg": [(4, e, None) for e in ("merged4s_hneg_cv4", "merged4s_hneg_s101_cv4", "merged4s_hneg_s202_cv4")],
         "abshneg": [(4, e, "yolo_dataset_merged4s_abshneg_clean_fold4")
                     for e in ("merged4s_abshneg_cv4", "merged4s_abshneg_s101_cv4", "merged4s_abshneg_s202_cv4")]}
FOLDS = {"baseline": [(k, "merged4s_cv%d" % k, None) for k in range(5)],
         "hneg": [(k, "merged4s_hneg_cv%d" % k, None) for k in range(5)],
         "abshneg": [(k, "merged4s_abshneg_cv%d" % k, "yolo_dataset_merged4s_abshneg_clean_fold%d" % k) for k in range(5)]}
rid_of = lambda s: s[:s.rfind("_")]


def extra(k, exp, dset, man, ann, fa_target=None):
    d = dset or "yolo_dataset_merged4s_clean_fold%d" % k
    pr, g = ef.infer(exp, d, "eval_foldcache_rebuild_%s.pkl" % exp)
    keep = [s for s in g if rid_of(s) in ann]
    nrm = [s for s in g if rid_of(s) not in ann and man[rid_of(s)]["source"] == "nmt4k"]
    hrs = len(nrm) * 4 / 3600
    fa = lambda c: sum(1 for s in nrm for b in pr.get(s, []) if b[1] >= c) / hrs
    ev = F.event_metrics(pr, g, keep, 0.15, F.IOU)
    never = {c: [0, 0] for c in range(3)}
    for s in keep:
        pl = [b for b in pr.get(s, []) if b[1] >= 0.02]
        for gc, gb in g[s]:
            never[gc][1] += 1
            if not any(F.en.temporal_iou(pb, gb) >= F.IOU for _c, _s, pb in pl):
                never[gc][0] += 1
    out = {"R": ev["R"], "missed": ev["n_gt"] - ev["tp"], "n_gt": ev["n_gt"],
           "R05": F.event_metrics(pr, g, keep, 0.05, F.IOU)["R"], "fa": fa(0.15),
           "never": {F.CLASSES[c]: v[0] / max(v[1], 1) for c, v in never.items()},
           "never_all": sum(v[0] for v in never.values()) / max(sum(v[1] for v in never.values()), 1)}
    if fa_target is not None:
        grid = [x / 1000 for x in range(20, 701, 5)]
        c = min(grid, key=lambda t: abs(fa(t) - fa_target))
        out["eqfa"] = {"conf": c, "R": F.event_metrics(pr, g, keep, c, F.IOU)["R"], "fa": fa(c)}
    return out


def main():
    ap = argparse.ArgumentParser()
    gx = ap.add_mutually_exclusive_group(required=True)
    gx.add_argument("--seeds", action="store_true")
    gx.add_argument("--folds", action="store_true")
    a = ap.parse_args()
    mode, arms = ("seeds", SEEDS) if a.seeds else ("folds", FOLDS)
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    fold_of = json.load(open("eeg_data/merged_folds4s_clean.json"))
    ann = {k for k, r in man.items() if r["csv"]}
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    ref = [extra(k, e, d, man, ann) for k, e, d in arms["hneg"]]
    res, ex, auc = {}, {}, {}
    for arm, runs in arms.items():
        res[arm] = [F.fold_metrics(k, ann, exp=e, dset=d) for k, e, d in runs]
        ex[arm] = [extra(k, e, d, man, ann, fa_target=ref[i]["fa"]) for i, (k, e, d) in enumerate(runs)]
        if a.seeds:
            auc[arm] = statistics.mean(RL.auroc(*EH.rec_scores([(k, e)], man, fold_of)) for k, e, _d in runs)
        else:
            auc[arm] = RL.auroc(*EH.rec_scores([(k, e) for k, e, _d in runs], man, fold_of))
    names = list(arms)
    mu = lambda v: statistics.mean(v)
    sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
    row = lambda lab, vals, fmt="%.4f": p("%-34s" % lab + "".join("%20s" % (fmt % v) for v in vals))
    p("=" * 100)
    p("ABSOLUTE AMPLITUDE - %s   (recall first; mean over runs)" % ("FOLD 4, 3 SEEDS" if a.seeds else "5-FOLD, SEED 0"))
    p("=" * 100)
    p("%-34s" % "" + "".join("%20s" % n for n in names))
    p("-- events found (recall first)")
    row("event recall @0.15", [mu([x["R"] for x in ex[n]]) for n in names])
    row("missed events (sum)", [sum(x["missed"] for x in ex[n]) for n in names], "%d")
    row("event recall @0.05", [mu([x["R05"] for x in ex[n]]) for n in names])
    row("recall at hneg's false-alarm rate", [mu([x["eqfa"]["R"] for x in ex[n]]) for n in names])
    row("   (threshold used)", [mu([x["eqfa"]["conf"] for x in ex[n]]) for n in names], "%.3f")
    row("never proposed, all", [mu([x["never_all"] for x in ex[n]]) for n in names])
    for c in F.CLASSES:
        row("never proposed, %s" % c, [mu([x["never"][c] for x in ex[n]]) for n in names])
    p("-- main metrics")
    for lab, f in (("event F1", lambda m: m["event"]["F1"]), ("event precision", lambda m: m["event"]["P"]),
                   ("window F1", lambda m: m["window"]["F1"]), ("window specificity", lambda m: m["window"]["spec"])):
        p("%-34s" % lab + "".join("%20s" % ("%.4f +- %.4f" % (mu([f(m) for m in res[n]]), sd([f(m) for m in res[n]]))) for n in names))
    for c in F.CLASSES:
        row("%s event F1" % c, [mu([m["event_per_group"][c]["F1"] for m in res[n]]) for n in names])
        row("%s event recall" % c, [mu([m["event_per_group"][c]["R"] for m in res[n]]) for n in names])
        row("%s window F1" % c, [mu([m["window_per_group"][c]["F1"] for m in res[n]]) for n in names])
    row("mAP50", [mu([(m.get("yolo_test") or {}).get("mAP50", float("nan")) for m in res[n]]) for n in names])
    p("-- false alarms and recordings")
    row("FA/hour, NMT-4K normal @0.15", [mu([x["fa"] for x in ex[n]]) for n in names], "%.1f")
    row("recording AUROC", [auc[n] for n in names])
    dR = mu([x["eqfa"]["R"] for x in ex["abshneg"]]) - mu([x["eqfa"]["R"] for x in ex["hneg"]])
    dF = mu([m["event"]["F1"] for m in res["abshneg"]]) - mu([m["event"]["F1"] for m in res["hneg"]])
    dR15 = mu([x["R"] for x in ex["abshneg"]]) - mu([x["R"] for x in ex["hneg"]])
    go = (dR >= 0.010 or dF >= 0.010) and dR15 >= -0.005
    p("")
    p("abshneg vs hneg: recall at equal false alarms %+.4f, event F1 %+.4f, recall @0.15 %+.4f" % (dR, dF, dR15))
    if a.seeds:
        p("SCREEN: %s" % ("PASS - run the 5 folds" if go else "FAIL - stop, do not run the 5 folds"))
    json.dump({"metrics": {n: res[n] for n in names}, "extra": ex, "auroc": auc,
               "delta": {"recall_eqfa": dR, "event_F1": dF, "recall_015": dR15}, "continue": go},
              open("eval_abs_%s.json" % mode, "w"), indent=1, default=str)
    open("eval_abs_%s.log" % mode, "w").write("\n".join(L) + "\n")
    if a.seeds and not go:
        open("abs_state/SCREEN_FAILED", "w").write("see eval_abs_seeds.log\n")


if __name__ == "__main__":
    main()
