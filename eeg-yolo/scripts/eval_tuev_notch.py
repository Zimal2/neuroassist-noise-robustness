"""
TUEV EXTERNAL TEST, 60 Hz NOTCH render - hneg vs baseline, no training                  (2026-12-09)
==============================================================================
Runs the 5 fold models of hneg (best) and baseline on the TUEV windows rendered
by build_tuev.py and reports mean +- sd over the 5 fold models (recall first).
TUEV only labels Epileptiform-type events (SPSW + GPED -> class 0), so:
  * main event metrics are Epileptiform only (class-aware, Epi predictions only)
    plus class-agnostic recall (any box finds the event);
  * window F1 = Epileptiform window F1 @0.08 (as our per-group window F1);
  * windows holding PLED are left out of the main metrics; PLED recall is
    reported on its own (any box with tIoU >= 0.30 on a PLED interval);
  * false alarms: Epileptiform boxes per hour on BCKG-only windows, plus all
    boxes per hour (Slowing/LV boxes may be real but unlabelled in TUEV), and
    the share of ARTF/EYEM windows that get an Epileptiform box.
Reference (NMT 5-fold, hneg): Epileptiform event F1 0.530, recall 0.481,
window F1 0.815.  Writes eval_tuev.log / .json; caches tuev_ext_notch/cache_<exp>.pkl.
"""
import json
import statistics

import eval_noneg as en
import eval_noneg_folds as ef
import fold_metrics as F

DSET = "tuev_ext_notch/yolo_dataset"
ARMS = {"baseline": ["merged4s_cv%d" % k for k in range(5)],
        "hneg": ["merged4s_hneg_cv%d" % k for k in range(5)]}


def score(exp, meta):
    pr, g = ef.infer(exp, DSET, "tuev_ext_notch/cache_%s.pkl" % exp)
    main = [s for s in g if s in meta and not meta[s]["pled"]]
    bck = [s for s in main if not meta[s]["codes"]]
    art = [s for s in main if meta[s]["n_epi"] == 0 and any(c in ("artf", "eyem") for c in meta[s]["codes"])]
    pled = [s for s in g if s in meta and meta[s]["pled"]]
    hrs = len(bck) * 4 / 3600
    epi_only = {s: [b for b in v if b[0] == 0] for s, v in pr.items()}
    ev = F.event_metrics(pr, g, main, 0.15, F.IOU, cls=0, class_aware=True)
    agn = F.event_metrics(pr, g, main, 0.15, F.IOU)
    n_found = n_pl = 0
    for s in pled:
        pl = [b for b in pr.get(s, []) if b[1] >= 0.15]
        for x0, x1 in meta[s]["pled"]:
            n_pl += 1
            n_found += any(en.temporal_iou(pb, (x0, 0, x1, 1)) >= F.IOU for _c, _s, pb in pl)
    wm = F.window_metrics(pr, g, main, 0.08, cls=0)
    return {
        "R_epi": ev["R"], "P_epi": ev["P"], "F1_epi": ev["F1"], "missed": ev["n_gt"] - ev["tp"], "n_gt": ev["n_gt"],
        "R_any": agn["R"],
        "R05_epi": F.event_metrics(pr, g, main, 0.05, F.IOU, cls=0, class_aware=True)["R"],
        "win_F1": wm["F1"], "win_sens": wm["sens"], "win_spec": wm["spec"], "win_prec": wm["prec"],
        "n_pos_win": wm["n_pos"], "n_neg_win": wm["n_neg"],
        "fa_epi": sum(1 for s in bck for b in epi_only.get(s, []) if b[1] >= 0.15) / hrs,
        "fa_all": sum(1 for s in bck for b in pr.get(s, []) if b[1] >= 0.15) / hrs,
        "art_flag": sum(any(b[1] >= 0.15 for b in epi_only.get(s, [])) for s in art) / max(len(art), 1),
        "pled_R": n_found / max(n_pl, 1), "n_pled": n_pl,
        "n": {"main": len(main), "bckg": len(bck), "artf_eyem": len(art), "pled": len(pled)},
    }


def main():
    meta = {w["stub"]: w for r in json.load(open("tuev_ext_notch/windows.json")) for w in r["windows"]}
    L = []
    p = lambda s="": (print(s, flush=True), L.append(s))
    res = {a: [score(e, meta) for e in exps] for a, exps in ARMS.items()}
    mu, sd = statistics.mean, statistics.stdev
    n = res["hneg"][0]["n"]
    p("=" * 86)
    p("TUEV + 60 Hz NOTCH (no training on TUEV) - mean +- sd over the 5 fold models")
    p("windows: %d main (%d BCKG-only = %.1f h sampled, %d ARTF/EYEM), %d PLED; %d Epileptiform events"
      % (n["main"], n["bckg"], n["bckg"] * 4 / 3600, n["artf_eyem"], n["pled"], res["hneg"][0]["n_gt"]))
    p("=" * 86)
    p("%-44s%21s%21s" % ("", "baseline", "hneg"))
    rows = [("-- events found (recall first)", None, None),
            ("Epi event recall @0.15 (Epi boxes)", "R_epi", "%.4f"), ("missed Epi events (mean)", "missed", "%.0f"),
            ("Epi event recall @0.05", "R05_epi", "%.4f"), ("event recall @0.15, any box class", "R_any", "%.4f"),
            ("PLED recall @0.15, any box (not in main)", "pled_R", "%.4f"),
            ("-- main metrics", None, None),
            ("Epi event F1 @0.15", "F1_epi", "%.4f"), ("Epi event precision", "P_epi", "%.4f"),
            ("Epi window F1 @0.08", "win_F1", "%.4f"), ("Epi window sensitivity", "win_sens", "%.4f"),
            ("Epi window specificity", "win_spec", "%.4f"),
            ("-- false alarms", None, None),
            ("Epi boxes/hour on BCKG @0.15", "fa_epi", "%.1f"), ("all boxes/hour on BCKG @0.15", "fa_all", "%.1f"),
            ("ARTF/EYEM windows with an Epi box", "art_flag", "%.4f")]
    for lab, k, fmt in rows:
        if k is None:
            p(lab)
            continue
        p("%-44s" % lab + "".join("%21s" % ((fmt + " +- " + fmt) % (mu([m[k] for m in res[a]]), sd([m[k] for m in res[a]])))
                                  for a in ARMS))
    p("")
    p("NMT reference (hneg, 5-fold): Epi event F1 0.530, Epi recall 0.481, Epi window F1 0.815")
    json.dump(res, open("eval_tuev_notch.json", "w"), indent=1)
    open("eval_tuev_notch.log", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
