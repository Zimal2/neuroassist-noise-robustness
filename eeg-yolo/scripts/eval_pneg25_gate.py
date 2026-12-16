"""
PILOT GATE FOR THE 25% UNCHECKED-NEGATIVE ARM                (step 3b eval)
===========================================================================
Applies the pre-registered continuation gates to merged4s_pneg25_cv4 seed 0,
using the exact code paths that produced the reference numbers:
  - inference + caching via eval_noneg.infer (conf 0.02, NMS 0.6, max_det 300)
  - annotated-view F1 and unchecked det/hr via audit_fullview's partition logic

Gates (both at conf 0.15, fold-4 test split):
  PASS   annotated det F1 >= 0.6531 (within 0.01 of no-neg mean 0.6631)
         AND unchecked det/hr <= 11.8 (>=25% below no-neg 15.7)

Writes eval_noneg_cache_merged4s_pneg25_cv4.pkl, eval_pneg25_gate_results.json
and eval_pneg25_gate.log. Does NOT touch eval_noneg_results.json.

--all-seeds: three-seed verdict. Scores pneg25 seeds 0/101/202 AND no-neg seeds
0/101/202 through this same code (no-neg from their existing caches), so the
paired seed differences are like-for-like. Gates unchanged, applied to the
three-seed MEAN; stability check flags any seed with F1 < 0.6367 (baseline
0.6267 + 0.01). Writes eval_pneg25_3seed_results.json / .log.
"""
import argparse, json, os, statistics
import eval_noneg as en
import audit_fullview as af

EXP = "merged4s_pneg25_cv4"
REF = {"noneg_F1": 0.6631, "noneg_dph": 15.7, "base_F1": 0.6267, "base_dph": 6.9}


def partition():
    man = json.load(open(af.MANIFEST))
    ann_recs = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    dur = {r["rec_id"]: (r.get("duration_sec") or 0.0) for r in man["recordings"]}
    lbl = os.path.join(af.DSET, "labels", "test")
    img = os.path.join(af.DSET, "images", "test")
    stubs = [f[:-4] for f in os.listdir(img) if f.endswith(".jpg")]
    rec_of = {s: s[:s.rfind("_")] for s in stubs}
    gts = {s: af.load_gt(s, lbl) for s in stubs}
    ann = {s for s in stubs if rec_of[s] in ann_recs}
    unc_hours = sum(dur.get(r, 0) for r in {rec_of[s] for s in stubs if s not in ann}) / 3600.0
    return stubs, gts, ann, unc_hours


def by_conf(preds, stubs, gts, ann, unc_hours):
    rows = {}
    for conf in en.THRESHOLDS:
        a = en.score(preds, gts, conf, 0.3, keep=ann)
        unc_n = sum(1 for s in stubs if s not in ann for q in preds.get(s, []) if q[1] >= conf)
        rows[conf] = dict(a, unc_n=unc_n, unc_per_hr=unc_n / unc_hours)
    return rows


SEEDS = {0: ("merged4s_pneg25_cv4", "merged4s_noneg_cv4"),
         101: ("merged4s_pneg25_s101_cv4", "merged4s_noneg_s101_cv4"),
         202: ("merged4s_pneg25_s202_cv4", "merged4s_noneg_s202_cv4")}


def all_seeds():
    stubs, gts, ann, unc_hours = partition()
    res = {}
    for sd, (pn, nn) in SEEDS.items():
        got_p = en.infer(pn, "eval_noneg_cache_%s.pkl" % pn)
        got_n = en.infer(nn, "eval_noneg_cache_%s.pkl" % nn)
        if got_p is None or got_n is None:
            raise SystemExit("missing weights/cache for seed %d" % sd)
        res[sd] = {"pneg25": by_conf(got_p[0], stubs, gts, ann, unc_hours),
                   "noneg": by_conf(got_n[0], stubs, gts, ann, unc_hours)}

    def ms(vals):
        return statistics.mean(vals), statistics.stdev(vals)

    L = ["=" * 78, "PNEG25 THREE-SEED VERDICT - fold 4, conf 0.15, temporal IoU >= 0.30",
         "=" * 78, "", "PER SEED (conf 0.15)",
         "%-6s %-7s %8s %7s %7s %11s" % ("seed", "arm", "ann F1", "P", "R", "det/hr unc")]
    for sd in SEEDS:
        for arm in ("pneg25", "noneg"):
            r = res[sd][arm][0.15]
            L.append("%-6d %-7s %8.4f %7.3f %7.3f %11.1f"
                     % (sd, arm, r["F1"], r["P"], r["R"], r["unc_per_hr"]))
    L += ["", "MEAN +- SD (n=3)"]
    summ = {}
    for arm in ("pneg25", "noneg"):
        summ[arm] = {}
        cells = []
        for k in ("F1", "P", "R", "unc_per_hr"):
            m, sdv = ms([res[sd][arm][0.15][k] for sd in SEEDS])
            summ[arm][k] = {"mean": m, "sd": sdv}
            cells.append("%s %.4f +- %.4f" % (k, m, sdv))
        L.append("%-7s " % arm + "   ".join(cells))
    L += ["", "PAIRED DIFFERENCE pneg25 - noneg (same seed)"]
    diffs = {k: [res[sd]["pneg25"][0.15][k] - res[sd]["noneg"][0.15][k] for sd in SEEDS]
             for k in ("F1", "P", "R", "unc_per_hr")}
    for k, v in diffs.items():
        m, sdv = ms(v)
        L.append("  %-11s %s   mean %+.4f  sd %.4f"
                 % (k, " ".join("%+.4f" % x for x in v), m, sdv))
    L += ["", "FIXED-THRESHOLD TABLE (3-seed mean)",
          "%6s | %8s %7s %7s %9s | %8s %7s %7s %9s"
          % ("conf", "pn25 F1", "P", "R", "det/hr", "noneg F1", "P", "R", "det/hr")]
    curve = {}
    for c in en.THRESHOLDS:
        row = {}
        for arm in ("pneg25", "noneg"):
            row[arm] = {k: statistics.mean(res[sd][arm][c][k] for sd in SEEDS)
                        for k in ("F1", "P", "R", "unc_per_hr")}
        curve[c] = row
        a, b = row["pneg25"], row["noneg"]
        L.append("%6.2f | %8.4f %7.3f %7.3f %9.1f | %8.4f %7.3f %7.3f %9.1f"
                 % (c, a["F1"], a["P"], a["R"], a["unc_per_hr"],
                    b["F1"], b["P"], b["R"], b["unc_per_hr"]))
    mF = summ["pneg25"]["F1"]["mean"]
    mD = summ["pneg25"]["unc_per_hr"]["mean"]
    f1_ok = mF >= REF["noneg_F1"] - 0.01
    dph_ok = mD <= REF["noneg_dph"] * 0.75
    collapsed = [sd for sd in SEEDS if res[sd]["pneg25"][0.15]["F1"] < REF["base_F1"] + 0.01]
    verdict = ("PASS" if f1_ok and dph_ok and not collapsed else
               "PROVISIONAL (mean passes, seed(s) %s near baseline)" % collapsed
               if f1_ok and dph_ok else "FAIL")
    L += ["", "GATES ON 3-SEED MEAN (unchanged from seed-0 pilot)",
          "  F1 mean %.4f  >= %.4f : %s" % (mF, REF["noneg_F1"] - 0.01, "PASS" if f1_ok else "FAIL"),
          "  det/hr mean %.1f <= %.1f : %s" % (mD, REF["noneg_dph"] * 0.75, "PASS" if dph_ok else "FAIL"),
          "  stability (no seed F1 < %.4f): %s" % (REF["base_F1"] + 0.01,
                                                   "OK" if not collapsed else "seeds %s" % collapsed),
          "  VERDICT: %s" % verdict]
    txt = "\n".join(L)
    print(txt)
    open("eval_pneg25_3seed.log", "w").write(txt + "\n")
    json.dump({"reference": REF, "unchecked_hours": unc_hours,
               "per_seed": {str(k): v for k, v in res.items()}, "summary": summ,
               "paired_diff": diffs, "curve_mean": curve, "verdict": verdict,
               "collapsed_seeds": collapsed}, open("eval_pneg25_3seed_results.json", "w"), indent=1)


def main():
    preds, _ = en.infer(EXP, "eval_noneg_cache_%s.pkl" % EXP)
    stubs, gts, ann, unc_hours = partition()

    out = {"exp": EXP, "reference": REF, "unchecked_hours": unc_hours, "by_conf": by_conf(preds, stubs, gts, ann, unc_hours)}

    g = out["by_conf"][0.15]
    best = max(out["by_conf"].items(), key=lambda kv: kv[1]["F1"])
    f1_ok = g["F1"] >= REF["noneg_F1"] - 0.01
    dph_ok = g["unc_per_hr"] <= REF["noneg_dph"] * 0.75
    out["gate"] = {"F1_at_015": g["F1"], "dph_at_015": g["unc_per_hr"],
                   "F1_gate": f1_ok, "dph_gate": dph_ok,
                   "best_F1": best[1]["F1"], "best_conf": best[0]}
    L = ["=" * 70, "PNEG25 PILOT GATE - fold 4, seed 0, conf 0.15", "=" * 70,
         "%-14s %9s %9s %11s" % ("arm", "ann F1", "P/R", "det/hr unc"),
         "%-14s %9.4f %9s %11.1f" % ("baseline", REF["base_F1"], "", REF["base_dph"]),
         "%-14s %9.4f %9s %11.1f" % ("no-neg", REF["noneg_F1"], "", REF["noneg_dph"]),
         "%-14s %9.4f %4.3f/%4.3f %8.1f" % ("pneg25 s0", g["F1"], g["P"], g["R"], g["unc_per_hr"]),
         "", "best annotated F1 %.4f @ conf %.2f" % (best[1]["F1"], best[0]),
         "F1 gate  (>= %.4f): %s" % (REF["noneg_F1"] - 0.01, "PASS" if f1_ok else "FAIL"),
         "det/hr gate (<= %.1f): %s" % (REF["noneg_dph"] * 0.75, "PASS" if dph_ok else "FAIL")]
    txt = "\n".join(L)
    print(txt)
    open("eval_pneg25_gate.log", "w").write(txt + "\n")
    json.dump(out, open("eval_pneg25_gate_results.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-seeds", action="store_true")
    if ap.parse_args().all_seeds:
        all_seeds()
    else:
        main()
