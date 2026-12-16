"""
RECALL-FIRST REPORT - "how many real events does each model miss?"  (2026-12-01)
==============================================================================
The detector is a review aid: a neurologist checks every box, so a false box
costs a glance but a missing box hides an event. This report ranks models by
what they MISS, from the saved test predictions (no inference, no training).

Per arm (5-fold seed 0: baseline / no-neg / hneg; fold 4 x3 seeds: + hnegart):
  A. event recall / precision / missed events / never-read det/hour at
     conf 0.15 (standard) and lower, sensitivity-first thresholds
  B. per-group recall (class-aware) at 0.15 and 0.05
  C. SPARSE recordings: annotated test recordings with only 1-3 event boxes -
     recall, and recordings missed ENTIRELY (no event found)
  D. equal false-alarm budget: recall when each model's threshold is set so it
     fires at the baseline's never-read rate (baseline @ conf 0.15)
  E. recording gate on sparse recordings: hard gate (tau 0.3) vs SAFE gate
     (boxes >= 0.5 always kept, gate only weaker boxes)
Event matching: tIoU >= 0.30, class-agnostic (as the main event F1).
Writes recall_report.log / .json.
"""
import json
import statistics
from collections import defaultdict

import eval_noneg_folds as ef
import fold_metrics as F

FOLDS = {"baseline": "merged4s_cv%d", "no-neg": "merged4s_noneg_cv%d", "hneg": "merged4s_hneg_cv%d"}
SEEDS = {"baseline": ["merged4s_cv4", "merged4s_s101_cv4", "merged4s_s202_cv4"],
         "no-neg": ["merged4s_noneg_cv4", "merged4s_noneg_s101_cv4", "merged4s_noneg_s202_cv4"],
         "hneg": ["merged4s_hneg_cv4", "merged4s_hneg_s101_cv4", "merged4s_hneg_s202_cv4"],
         "hnegart": ["merged4s_hnegart_cv4", "merged4s_hnegart_s101_cv4", "merged4s_hnegart_s202_cv4"]}
CONFS = (0.15, 0.10, 0.08, 0.05, 0.03)
rid_of = lambda s: s[:s.rfind("_")]


def gate(preds, tau, safe):
    """leave-one-window-out recording gate; safe=True keeps boxes >= 0.5 regardless."""
    top = defaultdict(list)
    for s, bx in preds.items():
        top[rid_of(s)].append((max([b[1] for b in bx], default=0.0), s))
    best2 = {r: sorted(v, reverse=True)[:2] for r, v in top.items()}
    out = {}
    for s, bx in preds.items():
        b2 = best2[rid_of(s)]
        other = b2[1][0] if (b2[0][1] == s and len(b2) > 1) else (0.0 if b2[0][1] == s else b2[0][0])
        if other >= tau:
            out[s] = bx
        else:
            out[s] = [b for b in bx if b[1] >= 0.5] if safe else []
    return out


def run_metrics(k, exp, ann, budget=None):
    preds, gts = ef.infer(exp, "yolo_dataset_merged4s_clean_fold%d" % k, "eval_foldcache_rebuild_%s.pkl" % exp)
    keep = [s for s in gts if rid_of(s) in ann]
    unread = [s for s in gts if rid_of(s) not in ann]
    hours = len(unread) * 4 / 3600
    nev = defaultdict(int)
    for s in keep:
        nev[rid_of(s)] += len(gts[s])
    sparse = {r for r, n in nev.items() if 1 <= n <= 3}
    sp_keep = [s for s in keep if rid_of(s) in sparse]

    def rate(pp, c):
        return sum(1 for s in unread for b in pp.get(s, []) if b[1] >= c) / hours

    def missed_recs(pp, c):
        found = defaultdict(int)
        for s in sp_keep:
            pl = [p for p in pp.get(s, []) if p[1] >= c]
            found[rid_of(s)] += len(F.match(pl, gts[s], F.IOU, False))
        return sum(1 for r in sparse if found[r] == 0)

    m = {"A": {}, "B": {}, "C": {}, "E": {}, "n_sparse": len(sparse)}
    for c in CONFS:
        ev = F.event_metrics(preds, gts, keep, c, F.IOU)
        m["A"][c] = dict(R=ev["R"], P=ev["P"], F1=ev["F1"], missed=ev["n_gt"] - ev["tp"], n_gt=ev["n_gt"], fph=rate(preds, c))
        sp = F.event_metrics(preds, gts, sp_keep, c, F.IOU)
        m["C"][c] = dict(R=sp["R"], n_gt=sp["n_gt"], missed_recs=missed_recs(preds, c))
    for c in (0.15, 0.05):
        m["B"][c] = {F.CLASSES[g]: F.event_metrics(preds, gts, keep, c, F.IOU, cls=g, class_aware=True)["R"] for g in range(3)}
    if budget is not None:          # threshold giving the baseline's never-read rate
        grid = [x / 1000 for x in range(20, 701, 5)]
        c = min(grid, key=lambda t: abs(rate(preds, t) - budget))
        ev = F.event_metrics(preds, gts, keep, c, F.IOU)
        m["D"] = dict(conf=c, R=ev["R"], P=ev["P"], fph=rate(preds, c))
    for name, pp in (("none", preds), ("hard gate 0.3", gate(preds, 0.3, False)), ("safe gate 0.3", gate(preds, 0.3, True))):
        ev = F.event_metrics(pp, gts, keep, 0.15, F.IOU)
        sp = F.event_metrics(pp, gts, sp_keep, 0.15, F.IOU)
        m["E"][name] = dict(R=ev["R"], sparse_R=sp["R"], missed_recs=missed_recs(pp, 0.15), fph=rate(pp, 0.15))
    return m


def main():
    man = json.load(open("eeg_data/merged_manifest.json"))
    ann = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    mu = lambda v: statistics.mean(v)
    sd = lambda v: statistics.stdev(v) if len(v) > 1 else 0.0
    out = {}
    for mode, arms in (("5-FOLD, SEED 0", {a: [(k, pat % k) for k in range(5)] for a, pat in FOLDS.items()}),
                       ("FOLD 4, 3 SEEDS", {a: [(4, e) for e in ex] for a, ex in SEEDS.items()})):
        # baseline never-read rate at 0.15, per run position, is the false-alarm budget
        base = [run_metrics(k, e, ann) for k, e in arms["baseline"]]
        budgets = [b["A"][0.15]["fph"] for b in base]
        res = {a: [run_metrics(k, e, ann, budget=budgets[i]) for i, (k, e) in enumerate(runs)] for a, runs in arms.items()}
        names = list(res)
        p("=" * 104)
        p("RECALL-FIRST REPORT - %s   (mean +- sd over runs; missed = event boxes not found, summed)" % mode)
        p("=" * 104)
        p("A. EVENTS FOUND vs CONFIDENCE THRESHOLD")
        p("%-8s %-10s" % ("conf", "") + "".join("%22s" % n for n in names))
        for c in CONFS:
            for lab, f, fmt in (("recall", lambda m: m["A"][c]["R"], "%.4f +- %.4f"),
                                ("precision", lambda m: m["A"][c]["P"], "%.4f +- %.4f"),
                                ("missed", lambda m: m["A"][c]["missed"], "sum %d"),
                                ("FA/hour", lambda m: m["A"][c]["fph"], "%.1f +- %.1f")):
                row = []
                for n in names:
                    v = [f(m) for m in res[n]]
                    row.append(fmt % (sum(v),) if fmt.startswith("sum") else fmt % (mu(v), sd(v)))
                p("%-8s %-10s" % ("%.2f" % c if lab == "recall" else "", lab) + "".join("%22s" % x for x in row))
        p("   (missed is out of %d event boxes; FA/hour = detections per hour on never-read recordings)"
          % sum(m["A"][0.15]["n_gt"] for m in res["baseline"]))
        p("")
        p("B. RECALL PER GROUP (class-aware)")
        for c in (0.15, 0.05):
            for g in F.CLASSES:
                p("%-8s %-14s" % ("%.2f" % c, g) + "".join("%22s" % ("%.4f" % mu([m["B"][c][g] for m in res[n]])) for n in names))
        p("")
        p("C. SPARSE RECORDINGS (only 1-3 event boxes; %d recordings per run on average)"
          % round(mu([m["n_sparse"] for m in res["baseline"]])))
        for c in (0.15, 0.05):
            p("%-8s %-22s" % ("%.2f" % c, "recall") + "".join("%22s" % ("%.4f" % mu([m["C"][c]["R"] for m in res[n]])) for n in names))
            p("%-8s %-22s" % ("", "recordings missed fully") + "".join("%22s" % ("%d" % sum(m["C"][c]["missed_recs"] for m in res[n])) for n in names))
        p("")
        p("D. SAME FALSE-ALARM BUDGET (each model's threshold set to fire at the baseline's conf-0.15 rate)")
        for lab, f in (("threshold", lambda m: m["D"]["conf"]), ("recall", lambda m: m["D"]["R"]),
                       ("precision", lambda m: m["D"]["P"]), ("FA/hour", lambda m: m["D"]["fph"])):
            p("%-31s" % lab + "".join("%22s" % (("%.1f" if lab == "FA/hour" else "%.4f") % mu([f(m) for m in res[n]])) for n in names))
        p("")
        p("E. RECORDING GATE at conf 0.15: does it delete real events in sparse recordings?")
        for g in ("none", "hard gate 0.3", "safe gate 0.3"):
            p("   %s" % g)
            for lab, f, fmt in (("recall (all)", lambda m: m["E"][g]["R"], "%.4f"),
                                ("recall (sparse recs)", lambda m: m["E"][g]["sparse_R"], "%.4f"),
                                ("sparse recs missed fully", lambda m: m["E"][g]["missed_recs"], "sum"),
                                ("FA/hour", lambda m: m["E"][g]["fph"], "%.1f")):
                p("%-31s" % ("      " + lab) + "".join("%22s" % (("%d" % sum(f(m) for m in res[n])) if fmt == "sum"
                                                                  else fmt % mu([f(m) for m in res[n]])) for n in names))
        p("")
        out[mode] = res
    json.dump(out, open("recall_report.json", "w"), indent=1, default=str)
    open("recall_report.log", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
