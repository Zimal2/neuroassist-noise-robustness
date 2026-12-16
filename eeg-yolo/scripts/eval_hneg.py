"""
HARD-NEGATIVE ARMS vs NO-NEG vs BASELINE                           (2026-11-29)
==============================================================================
  --seeds   fold 4, 3 seeds per arm: baseline, no-neg, hneg (+ hnegart if present)
  --folds   5-fold seed 0: baseline, no-neg, hneg
Per arm: event F1 / window F1 (overall + per group), never-read det/hour, and
the recording-level AUROC (recording_level.py's unbiased 10% window sample,
detections/hour at conf 0.15, NMT-4K normal vs abnormal).
The question hneg must answer: keep no-neg's event-F1 gain (+0.026) while
pulling never-read firing and recording-level AUROC back to baseline.
Writes eval_hneg_<mode>.log / .json.
"""
import argparse
import json
import pickle
import statistics

import numpy as np

import build_merged_dataset as B
import fold_metrics as F
import recording_level as RL

SEEDS = {"baseline": ["merged4s_cv4", "merged4s_s101_cv4", "merged4s_s202_cv4"],
         "no-neg": ["merged4s_noneg_cv4", "merged4s_noneg_s101_cv4", "merged4s_noneg_s202_cv4"],
         "hneg": ["merged4s_hneg_cv4", "merged4s_hneg_s101_cv4", "merged4s_hneg_s202_cv4"],
         "hnegart": ["merged4s_hnegart_cv4", "merged4s_hnegart_s101_cv4", "merged4s_hnegart_s202_cv4"]}
FOLDARMS = {"baseline": "merged4s_cv%d", "no-neg": "merged4s_noneg_cv%d", "hneg": "merged4s_hneg_cv%d"}
import os
if os.environ.get("EEG_HNEG2"):          # round-2 report (2026-12-01)
    FOLDARMS["hneg2"] = "merged4s_hneg2_cv%d"


def rec_scores(runs, man, fold_of):
    """runs: [(fold, exp)] -> (abnormal scores, normal scores), NMT-4K only."""
    pos, neg = [], []
    for k, e in runs:
        pr = pickle.load(open("eval_foldcache_rebuild_%s.pkl" % e, "rb"))
        pr = pr[0] if isinstance(pr, tuple) else pr
        rec = {}
        for stub, bx in pr.items():
            rid, tag = stub[:stub.rfind("_")], stub[stub.rfind("_") + 1:]
            if not tag.startswith("w") or fold_of.get(rid) != k or not B.keep_normal(rid, int(tag[1:])):
                continue
            x = rec.setdefault(rid, [0, 0])
            x[0] += 1
            x[1] += sum(1 for b in bx if b[1] >= 0.15)
        for rid, (n, d) in rec.items():
            if n < 3 or man[rid]["source"] != "nmt4k":
                continue
            (pos if man[rid]["csv"] else neg).append(d / (n * 4 / 3600))
    return np.array(pos), np.array(neg)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--seeds", action="store_true")
    g.add_argument("--folds", action="store_true")
    a = ap.parse_args()
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    fold_of = json.load(open("eeg_data/merged_folds4s_clean.json"))
    ann = {k for k, r in man.items() if r["csv"]}
    if a.seeds:
        mode, arms = "seeds", {arm: [(4, e) for e in exps] for arm, exps in SEEDS.items()}
    else:
        mode, arms = "folds", {arm: [(k, pat % k) for k in range(5)] for arm, pat in FOLDARMS.items()}
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    res, auc = {}, {}
    for arm, runs in arms.items():
        res[arm] = []
        ok = []
        for k, e in runs:
            try:
                res[arm].append(F.fold_metrics(k, ann, exp=e))
                ok.append((k, e))
            except SystemExit as err:
                p("%s %s skipped: %s" % (arm, e, err))
        if a.seeds:
            # recording AUROC per seed (all on fold 4), then mean
            auc[arm] = [RL.auroc(*rec_scores([r], man, fold_of)) for r in ok]
        elif len(ok) == 5:
            auc[arm] = [RL.auroc(*rec_scores(ok, man, fold_of))]
    keys = [("event F1", lambda m: m["event"]["F1"]), ("  event P", lambda m: m["event"]["P"]),
            ("  event R", lambda m: m["event"]["R"]), ("window F1", lambda m: m["window"]["F1"]),
            ("  window spec", lambda m: m["window"]["spec"])] + \
           [("%s event F1" % c, (lambda c: lambda m: m["event_per_group"][c]["F1"])(c)) for c in F.CLASSES] + \
           [("%s window F1" % c, (lambda c: lambda m: m["window_per_group"][c]["F1"])(c)) for c in F.CLASSES] + \
           [("mAP50", lambda m: (m.get("yolo_test") or {}).get("mAP50", float("nan"))),
            ("never-read det/hour", lambda m: m["unread"]["det_per_hour"])]
    names = [x for x in arms if res[x]]
    p("=" * 100)
    p("HARD-NEGATIVE MINING - %s   (new data version)" % ("FOLD 4, 3 SEEDS PER ARM" if a.seeds else "5-FOLD, SEED 0"))
    p("=" * 100)
    p("%-24s" % "metric" + "".join("%19s" % n for n in names))
    summ = {}
    for lab, f in keys:
        row = []
        for n in names:
            v = [f(m) for m in res[n]]
            mu, sd = statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)
            summ.setdefault(lab, {})[n] = (mu, sd, len(v))
            row.append(("%.1f +- %.1f" if "hour" in lab else "%.4f +- %.4f") % (mu, sd))
        p("%-24s" % lab + "".join("%19s" % x for x in row))
    p("%-24s" % "recording AUROC" + "".join("%19s" % ("%.4f" % statistics.mean(auc[n]) if auc.get(n) else "-") for n in names))
    for n in names:
        summ.setdefault("recording AUROC", {})[n] = statistics.mean(auc[n]) if auc.get(n) else None
    if "hneg2" in names:
        p("")
        p("hneg2 vs baseline: event F1 %+.4f   hneg2 vs hneg: event F1 %+.4f   never-read det/hour hneg %.1f -> hneg2 %.1f"
          % (summ["event F1"]["hneg2"][0] - summ["event F1"]["baseline"][0], summ["event F1"]["hneg2"][0] - summ["event F1"]["hneg"][0],
             summ["never-read det/hour"]["hneg"][0], summ["never-read det/hour"]["hneg2"][0]))
    if "hneg" in names:
        d_b = summ["event F1"]["hneg"][0] - summ["event F1"]["baseline"][0]
        d_n = summ["event F1"]["hneg"][0] - summ["event F1"]["no-neg"][0]
        p("")
        p("hneg vs baseline: event F1 %+.4f (bar +0.020)   hneg vs no-neg: event F1 %+.4f" % (d_b, d_n))
        p("never-read det/hour: baseline %.1f, no-neg %.1f, hneg %.1f" % tuple(summ["never-read det/hour"][n][0] for n in ("baseline", "no-neg", "hneg")))
    json.dump({"summary": summ, "auroc": auc}, open("eval_%s_%s.json" % ("hneg2" if os.environ.get("EEG_HNEG2") else "hneg", mode), "w"), indent=1, default=str)
    open("eval_%s_%s.log" % ("hneg2" if os.environ.get("EEG_HNEG2") else "hneg", mode), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
