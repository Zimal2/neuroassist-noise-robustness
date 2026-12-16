"""
SLOWING SPLIT (slowsplit, 4 classes merged back to 3) vs tuev/hneg/baseline on NMT
(copy of eval_tuevtrain.py, left untouched)
HNEG + TUEV TRAINING (tuev) vs HNEG on NMT - recall-first report    (2026-12-09)
==============================================================================
Copy of eval_confneg.py (left untouched) with the tuev arm. Use --folds:
5 folds, seed 0: baseline, hneg, tuev, all on the identical baseline test
windows. Same recall-first metrics as eval_abs.py. Writes eval_tuevtrain_folds.log/.json.
"""
import argparse
import json
import statistics

import eval_hneg as EH
import eval_noneg_folds as ef
import fold_metrics as F
import recording_level as RL

SEEDS = {"hneg": [(4, e, None) for e in ("merged4s_hneg_cv4", "merged4s_hneg_s101_cv4", "merged4s_hneg_s202_cv4")],
         "tuev": []}   # no seed screen for tuev
FOLDS = {"baseline": [(k, "merged4s_cv%d" % k, None) for k in range(5)],
         "hneg": [(k, "merged4s_hneg_cv%d" % k, None) for k in range(5)],
         "tuev": [(k, "merged4s_tuev_cv%d" % k, "yolo_dataset_merged4s_tuev_clean_fold%d" % k) for k in range(5)],
         "slowsplit": [(k, "merged4s_slowsplit_cv%d" % k, None) for k in range(5)]}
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
    p("SLOWING SPLIT (focal/diffuse), NMT TEST - %s   (recall first; mean over runs)" % ("FOLD 4, 3 SEEDS" if a.seeds else "5-FOLD, SEED 0"))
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
    dR = mu([x["eqfa"]["R"] for x in ex["slowsplit"]]) - mu([x["eqfa"]["R"] for x in ex["tuev"]])
    dF = mu([m["event"]["F1"] for m in res["slowsplit"]]) - mu([m["event"]["F1"] for m in res["tuev"]])
    dR15 = mu([x["R"] for x in ex["slowsplit"]]) - mu([x["R"] for x in ex["tuev"]])
    go = (dR >= 0.010 or dF >= 0.010) and dR15 >= -0.005
    p("")
    p("slowsplit vs tuev: recall at equal false alarms %+.4f, event F1 %+.4f, recall @0.15 %+.4f" % (dR, dF, dR15))
    if a.seeds:
        p("SCREEN: %s" % ("PASS - run the 5 folds" if go else "FAIL - stop, do not run the 5 folds"))
    json.dump({"metrics": {n: res[n] for n in names}, "extra": ex, "auroc": auc,
               "delta": {"recall_eqfa": dR, "event_F1": dF, "recall_015": dR15}, "continue": go},
              open("eval_slowsplit_%s.json" % mode, "w"), indent=1, default=str)
    open("eval_slowsplit_%s.log" % mode, "w").write("\n".join(L) + "\n")
    if a.seeds and not go:
        open("slowsplit_state/SCREEN_FAILED", "w").write("see eval_slowsplit_seeds.log\n")


if __name__ == "__main__":
    main()
