"""
RECORDING-LEVEL EVALUATION - "is this EEG abnormal?"               (2026-11-29)
==============================================================================
Beniczky et al. (Lancet Digit Health 2026): finding every discharge is
"impossible and of questionable clinical relevance"; detectors should be judged
on whole recordings. We never reported this. NMT-4K labels every recording
normal / abnormal (abnormal = the annotated ones), so it costs no training.

UNBIASED WINDOW SAMPLE. A test split holds ALL event windows of an annotated
recording but only a 10% hash sample of background windows, so scoring all
available windows would hand abnormal recordings their events for free. Every
recording is therefore scored on the SAME uniform sample: grid windows w####
with build_merged_dataset.keep_normal(rec, idx) True - a deterministic 10% of
every recording, chosen without looking at events.

Per recording, score = detections per hour at conf >= c (and max conf).
Reported per arm (baseline / no-neg), 5 folds pooled (every recording scored
by the one model that never trained on it):
  AUROC, AUPRC, sensitivity at specificity 0.90 / 0.95, and at a fixed rule
  ("abnormal if >= N detections/hour") chosen on the OTHER folds.
Primary population: NMT-4K only (reader-labelled normal vs abnormal).
Old NMT-Events 'normals' are reported separately - 21 of 24 later read had events.
Writes recording_level.log / .json.
"""
import json
import pickle
from collections import defaultdict

import numpy as np

import build_merged_dataset as B

ARMS = {"baseline": "eval_foldcache_rebuild_merged4s_cv%d.pkl",
        "no-neg": "eval_foldcache_rebuild_merged4s_noneg_cv%d.pkl"}
CONFS = (0.15, 0.25, 0.40)


def auroc(pos, neg):
    s = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):          # average ties
        m = s == v; r[m] = r[m].mean()
    return (r[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auprc(pos, neg):
    s = np.r_[pos, neg]; y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-s, kind="mergesort"); y = y[o]
    tp = np.cumsum(y); prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def sens_at_spec(pos, neg, spec):
    t = np.quantile(neg, spec, method="higher")
    return float((pos > t).mean()), float(t)


def main():
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    fold_of = json.load(open("eeg_data/merged_folds4s_clean.json"))
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    out = {}
    for arm, pat in ARMS.items():
        rec = defaultdict(lambda: {"n": 0, "det": {c: 0 for c in CONFS}, "max": 0.0})
        for k in range(5):
            pr = pickle.load(open(pat % k, "rb"))
            pr = pr[0] if isinstance(pr, tuple) else pr
            for stub, bx in pr.items():
                rid, tag = stub[:stub.rfind("_")], stub[stub.rfind("_") + 1:]
                if not tag.startswith("w") or fold_of.get(rid) != k:
                    continue
                if not B.keep_normal(rid, int(tag[1:])):
                    continue
                x = rec[rid]
                x["n"] += 1
                for c in CONFS:
                    x["det"][c] += sum(1 for b in bx if b[1] >= c)
                x["max"] = max([x["max"]] + [b[1] for b in bx])
        # the cache holds only windows with predictions? no - every test image is a key;
        # recordings with no sampled window are dropped
        groups = {"NMT-4K abnormal": [], "NMT-4K normal": [], "old abnormal": [], "old normal": []}
        for rid, x in rec.items():
            if x["n"] < 3:
                continue
            r = man[rid]
            src = "NMT-4K" if r["source"] == "nmt4k" else "old"
            lab = "abnormal" if r["csv"] else "normal"
            groups["%s %s" % (src, lab)].append((rid, x))
        p("=" * 78)
        p("RECORDING LEVEL - %s   (uniform 10%% window sample, 5 folds pooled)" % arm)
        p("=" * 78)
        p("recordings: " + ", ".join("%s %d" % (g, len(v)) for g, v in groups.items()))
        p("median sampled windows per recording: %d (%.1f min)" % (
            np.median([x["n"] for v in groups.values() for _r, x in v]),
            np.median([x["n"] for v in groups.values() for _r, x in v]) * 4 / 60))
        res = {}
        for c in CONFS:
            score = lambda x: x["det"][c] / (x["n"] * 4 / 3600)
            pos = np.array([score(x) for _r, x in groups["NMT-4K abnormal"]])
            neg = np.array([score(x) for _r, x in groups["NMT-4K normal"]])
            negold = np.array([score(x) for _r, x in groups["old normal"]])
            s90, t90 = sens_at_spec(pos, neg, 0.90)
            s95, t95 = sens_at_spec(pos, neg, 0.95)
            # fixed rule chosen on the other folds (nested): threshold = 90% spec on other folds
            cv_tp = cv_fn = cv_tn = cv_fp = 0
            for k in range(5):
                tr_neg = np.array([score(x) for r_, x in groups["NMT-4K normal"] if fold_of[r_] != k])
                t = np.quantile(tr_neg, 0.90, method="higher")
                for r_, x in groups["NMT-4K abnormal"]:
                    if fold_of[r_] == k:
                        cv_tp += score(x) > t; cv_fn += score(x) <= t
                for r_, x in groups["NMT-4K normal"]:
                    if fold_of[r_] == k:
                        cv_tn += score(x) <= t; cv_fp += score(x) > t
            res[c] = {"AUROC": auroc(pos, neg), "AUPRC": auprc(pos, neg),
                      "sens@spec0.90": s90, "thr@spec0.90": t90, "sens@spec0.95": s95, "thr@spec0.95": t95,
                      "nested_rule_sens": cv_tp / (cv_tp + cv_fn), "nested_rule_spec": cv_tn / (cv_tn + cv_fp),
                      "median_det_per_hour": {"NMT-4K abnormal": float(np.median(pos)),
                                              "NMT-4K normal": float(np.median(neg)),
                                              "old normal": float(np.median(negold)) if len(negold) else None},
                      "AUROC_abn_vs_oldnormal": auroc(pos, negold) if len(negold) else None}
            r = res[c]
            p("conf %.2f  AUROC %.3f  AUPRC %.3f  sens@spec.90 %.3f  sens@spec.95 %.3f  | nested rule: sens %.3f spec %.3f"
              % (c, r["AUROC"], r["AUPRC"], r["sens@spec0.90"], r["sens@spec0.95"], r["nested_rule_sens"], r["nested_rule_spec"]))
            p("           median det/hour: abnormal %.0f, normal %.0f, old-campaign normal %.0f  (AUROC vs old normals %.3f)"
              % (r["median_det_per_hour"]["NMT-4K abnormal"], r["median_det_per_hour"]["NMT-4K normal"],
                 r["median_det_per_hour"]["old normal"] or 0, r["AUROC_abn_vs_oldnormal"] or 0))
        mx_pos = np.array([x["max"] for _r, x in groups["NMT-4K abnormal"]])
        mx_neg = np.array([x["max"] for _r, x in groups["NMT-4K normal"]])
        res["max_conf_AUROC"] = auroc(mx_pos, mx_neg)
        p("score = max confidence:  AUROC %.3f" % res["max_conf_AUROC"])
        out[arm] = res
    p("")
    p("Reference points (paper): SCORE-AI AUROC 0.89-0.96 per abnormality class; CNN normal/abnormal"
      " AUROC 0.917-0.925 (spec 92%, sens 74%). Different data - context only.")
    json.dump(out, open("recording_level.json", "w"), indent=1, default=str)
    open("recording_level.log", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
