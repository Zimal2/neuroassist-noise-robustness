"""
HNEG + TUEV NOTCH TRAINING - external test on the TUEV *eval* subset  (2026-12-10)
All arms scored on the 60 Hz NOTCH render of the 80 TUEV eval recordings (never
trained on): baseline, hneg (cached), tuev (raw-trained), tuevnotch (new).
Uses eval_tuev_notch.py (imported, unmodified). Reference: tuev on the RAW render
had Epi event F1 0.590 / window F1 0.912 (eval_tuevtrain_ext.log).
Writes eval_tuevnotch_ext.log / .json; new caches tuevnotch_cache/<exp>.pkl.
"""
import json, os, statistics
import eval_noneg_folds as ef
import eval_tuev_notch as ET

ARMS = dict(ET.ARMS, tuev=["merged4s_tuev_cv%d" % k for k in range(5)],
            tuevnotch=["merged4s_tuevnotch_cv%d" % k for k in range(5)])
os.makedirs("tuevnotch_cache", exist_ok=True)
_infer = ef.infer


def infer(exp, dset, cache):
    if "merged4s_tuev_cv" in exp or "merged4s_tuevnotch_cv" in exp:
        cache = "tuevnotch_cache/%s.pkl" % exp
    return _infer(exp, dset, cache)


ET.ef.infer = infer


def main():
    meta = {w["stub"]: w for r in json.load(open("tuev_ext_notch/windows.json")) if r["split"] == "eval" for w in r["windows"]}
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    res = {a: [ET.score(e, meta) for e in exps] for a, exps in ARMS.items()}
    mu, sd = statistics.mean, statistics.stdev
    n = res["hneg"][0]["n"]
    p("=" * 128)
    p("TUEV EVAL SUBSET, 60 Hz NOTCH render (80 recordings, never trained on) - mean +- sd over 5 fold models")
    p("windows: %d main (%d BCKG-only, %d ARTF/EYEM), %d PLED; %d Epileptiform events"
      % (n["main"], n["bckg"], n["artf_eyem"], n["pled"], res["hneg"][0]["n_gt"]))
    p("=" * 128)
    p("%-40s" % "" + "".join("%22s" % a for a in ARMS))
    for lab, k, fmt in [("Epi event recall @0.15", "R_epi", "%.4f"), ("missed Epi events (mean)", "missed", "%.0f"),
                        ("Epi event recall @0.05", "R05_epi", "%.4f"), ("event recall, any box class", "R_any", "%.4f"),
                        ("PLED recall (any box)", "pled_R", "%.4f"),
                        ("Epi event F1 @0.15", "F1_epi", "%.4f"), ("Epi event precision", "P_epi", "%.4f"),
                        ("Epi window F1 @0.08", "win_F1", "%.4f"), ("Epi window specificity", "win_spec", "%.4f"),
                        ("Epi boxes/hour on BCKG", "fa_epi", "%.1f"), ("all boxes/hour on BCKG", "fa_all", "%.1f"),
                        ("ARTF/EYEM windows with Epi box", "art_flag", "%.4f")]:
        p("%-40s" % lab + "".join("%22s" % ((fmt + " +- " + fmt) % (mu([m[k] for m in res[a]]), sd([m[k] for m in res[a]])))
                                  for a in ARMS))
    p("")
    p("reference: tuev on the RAW TUEV render - Epi event F1 0.590, window F1 0.912 (eval_tuevtrain_ext.log)")
    json.dump(res, open("eval_tuevnotch_ext.json", "w"), indent=1)
    open("eval_tuevnotch_ext.log", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
