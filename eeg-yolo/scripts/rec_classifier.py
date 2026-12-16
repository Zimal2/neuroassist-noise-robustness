"""
RECORDING-LEVEL CLASSIFIER ON TOP OF THE DETECTOR                    (2026-12-07)
==============================================================================
Beniczky et al. 2026 (SCORE-AI, SpikeNet): judge whole EEGs, normal vs abnormal.
Current recording score = ONE number (detections/hour at conf 0.15) -> AUROC 0.861
(hneg). Here a small classifier reads a richer summary of each recording's
detections and predicts abnormal. It only SCORES recordings; no box is removed,
so event recall is untouched.

Features per recording, from the same unbiased 10% uniform window sample
(build_merged_dataset.keep_normal) the current score uses, per detector arm:
  detections/hour at conf 0.05/0.10/0.15/0.25/0.40; per group det/hour @0.15 and
  max conf; share of windows with a box >= 0.08 / 0.25 / 0.50; mean, 90th pct and
  max of per-window top confidence; log of window count.
Each recording's features come from the one detector that never trained on it.
Classifier CV: the same 5 recording folds - fit on 4 folds' recordings, score
the 5th, pooled AUROC. Population: NMT-4K (reader-labelled normal vs abnormal).
Compared: current single score vs logistic regression vs gradient boosting, on
hneg features, and on hneg+baseline+abshneg features (recording-level ensemble).
Writes rec_classifier.log / .json.
"""
import json, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import build_merged_dataset as B
import recording_level as RL

ARMS = {"baseline": "merged4s_cv%d", "hneg": "merged4s_hneg_cv%d", "abshneg": "merged4s_abshneg_cv%d"}
man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
fold_of = json.load(open("eeg_data/merged_folds4s_clean.json"))

def feats(arm):
    out = {}
    for k in range(5):
        pr = pickle.load(open("eval_foldcache_rebuild_%s.pkl" % (ARMS[arm] % k), "rb"))
        pr = pr[0] if isinstance(pr, tuple) else pr
        rec = {}
        for stub, bx in pr.items():
            rid, tag = stub[:stub.rfind("_")], stub[stub.rfind("_") + 1:]
            if not tag.startswith("w") or fold_of.get(rid) != k or not B.keep_normal(rid, int(tag[1:])):
                continue
            rec.setdefault(rid, []).append(bx)
        for rid, ws in rec.items():
            if len(ws) < 3 or man[rid]["source"] != "nmt4k":
                continue
            h = len(ws) * 4 / 3600
            allb = [b for w in ws for b in w]
            top = np.array([max([b[1] for b in w], default=0.0) for w in ws])
            f = [sum(b[1] >= c for b in allb) / h for c in (0.05, 0.10, 0.15, 0.25, 0.40)]
            for g in range(3):
                f += [sum(b[0] == g and b[1] >= 0.15 for b in allb) / h, max([b[1] for b in allb if b[0] == g], default=0.0)]
            f += [(top >= t).mean() for t in (0.08, 0.25, 0.5)] + [top.mean(), np.percentile(top, 90), top.max(), np.log(len(ws))]
            out[rid] = (k, f, f[2])          # f[2] = det/hour @0.15 = current score
    return out

F = {a: feats(a) for a in ARMS}
rids = sorted(set.intersection(*(set(v) for v in F.values())))
y = np.array([1 if man[r]["csv"] else 0 for r in rids])
fold = np.array([F["hneg"][r][0] for r in rids])
X = {a: np.log1p(np.array([F[a][r][1] for r in rids])) for a in ARMS}
X["all3"] = np.hstack([X[a] for a in ARMS])

def cv(Xm, mk):
    s = np.zeros(len(y))
    for k in range(5):
        tr, te = fold != k, fold == k
        m = mk().fit(Xm[tr], y[tr]); s[te] = m.predict_proba(Xm[te])[:, 1]
    return s

mods = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000)),
        "boosting": lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)}
L, res = [], {}
p = lambda s="": (print(s, flush=True), L.append(s))
def report(name, s):
    pos, neg = s[y == 1], s[y == 0]
    r = dict(auroc=RL.auroc(pos, neg), auprc=RL.auprc(pos, neg), sens90=RL.sens_at_spec(pos, neg, 0.90)[0], sens95=RL.sens_at_spec(pos, neg, 0.95)[0])
    # per-fold AUROC spread
    r["fold_auroc"] = [RL.auroc(s[(fold == k) & (y == 1)], s[(fold == k) & (y == 0)]) for k in range(5)]
    res[name] = r
    p("%-36s AUROC %.4f  AUPRC %.4f  sens@spec0.90 %.3f  sens@spec0.95 %.3f  (fold AUROC sd %.3f)" %
      (name, r["auroc"], r["auprc"], r["sens90"], r["sens95"], np.std(r["fold_auroc"])))
p("RECORDING-LEVEL: NMT-4K, %d recordings (%d abnormal, %d normal), 5-fold pooled" % (len(y), y.sum(), (1 - y).sum()))
for a in ARMS:
    report("current score (det/h @0.15) - %s" % a, np.array([F[a][r][2] for r in rids]))
for xs in ("baseline", "hneg", "all3"):
    for mn, mk in mods.items():
        report("%s on %s features" % (mn, xs), cv(X[xs], mk))
json.dump(res, open("rec_classifier.json", "w"), indent=1, default=float)
open("rec_classifier.log", "w").write("\n".join(L) + "\n")
