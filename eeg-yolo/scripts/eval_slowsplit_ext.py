"""
SLOWING SPLIT - external test on the TUEV *eval* subset              (2026-12-12)
Copy of eval_tuevtrain_ext.py (untouched) plus the slowsplit arm, whose merged
(class 3 -> 1) predictions infer_slowsplit.py wrote to slowsplit_cache/.
Writes eval_slowsplit_ext.log / .json.
"""
import json, os, statistics
import eval_noneg_folds as ef
import eval_tuev as ET

ARMS = dict(ET.ARMS, tuev=["merged4s_tuev_cv%d" % k for k in range(5)],
            slowsplit=["merged4s_slowsplit_cv%d" % k for k in range(5)])
_infer = ef.infer


def infer(exp, dset, cache):
    if "merged4s_tuev_cv" in exp:
        cache = "tuevtrain_cache/%s.pkl" % exp
    if "merged4s_slowsplit_cv" in exp:
        cache = "slowsplit_cache/%s_tuev.pkl" % exp
        if not os.path.exists(cache):
            raise SystemExit("run infer_slowsplit.py first: %s missing" % cache)
    return _infer(exp, dset, cache)


ET.ef.infer = infer
def main():
    meta = {w["stub"]: w for r in json.load(open("tuev_ext/windows.json")) if r["split"] == "eval" for w in r["windows"]}
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    res = {a: [ET.score(e, meta) for e in exps] for a, exps in ARMS.items()}
    mu, sd = statistics.mean, statistics.stdev
    n = res["hneg"][0]["n"]
    p("=" * 107)
    p("TUEV EVAL SUBSET (80 recordings, never trained on) - mean +- sd over 5 fold models")
    p("windows: %d main (%d BCKG-only, %d ARTF/EYEM), %d PLED; %d Epileptiform events"
      % (n["main"], n["bckg"], n["artf_eyem"], n["pled"], res["hneg"][0]["n_gt"]))
    p("=" * 107)
    p("%-44s" % "" + "".join("%21s" % a for a in ARMS))
    for lab, k, fmt in [("Epi event recall @0.15", "R_epi", "%.4f"), ("missed Epi events (mean)", "missed", "%.0f"),
                        ("Epi event recall @0.05", "R05_epi", "%.4f"), ("event recall, any box class", "R_any", "%.4f"),
                        ("PLED recall (any box)", "pled_R", "%.4f"),
                        ("Epi event F1 @0.15", "F1_epi", "%.4f"), ("Epi event precision", "P_epi", "%.4f"),
                        ("Epi window F1 @0.08", "win_F1", "%.4f"), ("Epi window specificity", "win_spec", "%.4f"),
                        ("Epi boxes/hour on BCKG", "fa_epi", "%.1f"), ("all boxes/hour on BCKG", "fa_all", "%.1f"),
                        ("ARTF/EYEM windows with Epi box", "art_flag", "%.4f")]:
        p("%-44s" % lab + "".join("%21s" % ((fmt + " +- " + fmt) % (mu([m[k] for m in res[a]]), sd([m[k] for m in res[a]])))
                                  for a in ARMS))
    json.dump(res, open("eval_slowsplit_ext.json", "w"), indent=1)
    open("eval_slowsplit_ext.log", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
