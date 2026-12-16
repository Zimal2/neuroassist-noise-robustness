"""
NO-NEG vs BASELINE ON THE NEW DATA VERSION                        (2026-11-28)
==============================================================================
Re-runs the project's best near-miss (no-neg: +0.0155 annotated event F1 on
the OLD data, below the +0.020 bar) on the corrected NMT-4K / fresh NMT-Events
corpus. Same design as before (prep_fold_noneg.py): train on annotated
recordings only; val and test are the unfiltered baseline splits, so every arm
is scored on identical test windows. Epochs 23 / patience 0 = step match on
this data (train keeps 52.8-54.0%).

  --seeds   fold 4, 3 seeds per arm (0 / 101 / 202). The project's bar:
            +0.020 event F1 or +0.025 mAP50, mean over 3 seeds.
  --folds   5-fold, seed 0, paired per fold against merged4s_cv{k}.

Every arm gets the full fold_metrics report (event + window F1, overall and per
group, mAP50, ...) plus firing on never-read recordings, which no metric can
adjudicate - that is what the blind audit pack is for.
Writes eval_followups_<mode>.log / .json.
"""
import argparse
import json
import statistics

import fold_metrics as F

BAR_F1, BAR_MAP = 0.020, 0.025
SEEDS = {"baseline": ["merged4s_cv4", "merged4s_s101_cv4", "merged4s_s202_cv4"],
         "no-neg": ["merged4s_noneg_cv4", "merged4s_noneg_s101_cv4", "merged4s_noneg_s202_cv4"]}

KEYS = [("event F1", lambda m: m["event"]["F1"]),
        ("  event P", lambda m: m["event"]["P"]),
        ("  event R", lambda m: m["event"]["R"]),
        ("window F1", lambda m: m["window"]["F1"]),
        ("  window sens", lambda m: m["window"]["sens"]),
        ("  window spec", lambda m: m["window"]["spec"])] + \
       [(f"{c} event F1", (lambda c: lambda m: m["event_per_group"][c]["F1"])(c)) for c in F.CLASSES] + \
       [(f"{c} window F1", (lambda c: lambda m: m["window_per_group"][c]["F1"])(c)) for c in F.CLASSES] + \
       [("class-aware event F1", lambda m: m["event_class_aware"]["F1"]),
        ("classification acc.", lambda m: m["classification"]["overall"]),
        ("mAP50", lambda m: (m.get("yolo_test") or {}).get("mAP50", float("nan"))),
        ("mAP50-95", lambda m: (m.get("yolo_test") or {}).get("mAP50-95", float("nan"))),
        ("never-read det/hour", lambda m: m["unread"]["det_per_hour"])]


def ms(v):
    v = [x for x in v if x == x]
    if not v:
        return float("nan"), float("nan")
    return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--seeds", action="store_true")
    g.add_argument("--folds", action="store_true")
    a = ap.parse_args()
    man = json.load(open("eeg_data/merged_manifest.json"))
    ann = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    lines = []
    p = lambda s="": (print(s, flush=True), lines.append(s))

    if a.seeds:
        mode, title = "seeds", "FOLD 4, 3 SEEDS PER ARM"
        arms = {arm: [(4, e) for e in exps] for arm, exps in SEEDS.items()}
    else:
        mode, title = "folds", "5-FOLD, SEED 0, PAIRED PER FOLD"
        arms = {"baseline": [(k, "merged4s_cv%d" % k) for k in range(5)],
                "no-neg": [(k, "merged4s_noneg_cv%d" % k) for k in range(5)]}

    res = {}
    for arm, runs in arms.items():
        res[arm] = []
        for k, e in runs:
            try:
                m = F.fold_metrics(k, ann, exp=e)
            except SystemExit as err:
                p("%s fold %d (%s) skipped: %s" % (arm, k, e, err))
                continue
            F.show_fold(m, p)
            res[arm].append(m)

    p("")
    p("=" * 78)
    p("NO-NEG vs BASELINE - %s   (new data version)" % title)
    p("=" * 78)
    p("%-26s %18s %18s %9s" % ("metric", "baseline", "no-neg", "delta"))
    summ = {}
    for name, f in KEYS:
        b = ms([f(m) for m in res["baseline"]])
        n = ms([f(m) for m in res["no-neg"]])
        summ[name] = {"baseline": b, "no-neg": n, "delta": n[0] - b[0]}
        fmt = "%.1f" if "hour" in name else "%.4f"
        p("%-26s %18s %18s %+9.4f" % (name, (fmt + " +- " + fmt) % b, (fmt + " +- " + fmt) % n, n[0] - b[0]))

    if a.folds:
        pb = {m["fold"]: m["event"]["F1"] for m in res["baseline"]}
        pn = {m["fold"]: m["event"]["F1"] for m in res["no-neg"]}
        both = sorted(set(pb) & set(pn))
        d = [pn[k] - pb[k] for k in both]
        p("\nper-fold event F1 delta: " + "  ".join("f%d %+.4f" % (k, x) for k, x in zip(both, d)))
        if len(d) > 1:
            mu, sd = statistics.mean(d), statistics.stdev(d)
            p("paired mean %+.4f +- %.4f  (%d/%d folds improve)" % (mu, sd, sum(x > 0 for x in d), len(d)))

    df, dm = summ["event F1"]["delta"], summ["mAP50"]["delta"]
    n_b, n_n = len(res["baseline"]), len(res["no-neg"])
    p("")
    p("BAR: +%.3f event F1 or +%.3f mAP50 (runs scored: baseline %d, no-neg %d)" % (BAR_F1, BAR_MAP, n_b, n_n))
    if (a.seeds and min(n_b, n_n) < 3) or (a.folds and min(n_b, n_n) < 5):
        p("VERDICT: INCOMPLETE - not every run has weights")
    elif df >= BAR_F1 or dm >= BAR_MAP:
        p("VERDICT: CLEARS THE BAR (event F1 %+.4f, mAP50 %+.4f)" % (df, dm))
    else:
        p("VERDICT: below the bar (event F1 %+.4f, mAP50 %+.4f)" % (df, dm))
    p("Never-read firing changes %.1f -> %.1f det/hour: whether those are events is"
      " what the blind audit pack (audit_windows/) is for." % (summ["never-read det/hour"]["baseline"][0],
                                                              summ["never-read det/hour"]["no-neg"][0]))
    json.dump({"per_run": res, "summary": summ}, open("eval_followups_%s.json" % mode, "w"), indent=1)
    open("eval_followups_%s.log" % mode, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
