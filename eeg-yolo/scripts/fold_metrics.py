"""
FULL METRICS FOR THE REBUILT BASELINE - per fold and 5-fold      (2026-11-26)
==============================================================================
The two MAIN metrics (projectEEG.md: "our focus is event level detection"):

  EVENT-LEVEL F1   per-window, class-agnostic, temporal IoU >= 0.30, conf 0.15,
                   one-to-one matching, annotated recordings only
  WINDOW-LEVEL F1  "does this 4 s window contain an event?", conf 0.08,
                   annotated recordings only

Both are also reported PER GROUP (Epileptiform / Slowing / Low Voltage):
  event level  : class-aware - a group's predictions vs that group's events
  window level : a window is positive for a group if it holds an event of it

Supporting metrics:
  class-aware event F1 (all groups), event F1 at temporal IoU >= 0.50,
  classification accuracy on located events (overall and per group),
  window-level F1 on the FULL test split (incl. never-read recordings, where
  every detection counts as a false alarm - a pessimistic view),
  mAP50 / mAP50-95 / P / R / per-group AP50 from the ultralytics test eval.

Inference settings are identical to eval_noneg_folds.py (conf 0.02 floor,
NMS 0.6, max_det 300), so these numbers share a code path with every
annotated-F1 figure in PROJECT_NOTES.

Usage:  python3 fold_metrics.py --fold 4        # one fold
        python3 fold_metrics.py --all           # every fold with weights + mean/sd
Writes fold_metrics_results.json and fold_metrics.log.
"""
import argparse
import json
import os
import statistics

import eval_noneg as en
import eval_noneg_folds as ef

CLASSES = ["Epileptiform", "Slowing", "Low Voltage"]
CONF_EVENT, CONF_WIN, IOU = 0.15, 0.08, 0.30


def match(pl, gl, iou_thr, class_aware):
    """One-to-one greedy matching, identical rule to eval_noneg.score.
    pl: [(cls, conf, box)], gl: [(cls, box)] -> list of (gt_idx, pred_idx)."""
    used, pairs = [False] * len(pl), []
    for gi, (gc, gb) in enumerate(gl):
        best_j, best_v = -1, 0.0
        for j, (pc, _s, pb) in enumerate(pl):
            if used[j] or (class_aware and pc != gc):
                continue
            v = en.temporal_iou(pb, gb)
            if v >= iou_thr and v > best_v:
                best_v, best_j = v, j
        if best_j >= 0:
            used[best_j] = True
            pairs.append((gi, best_j))
    return pairs


def prf(tp, n_pred, n_gt):
    P = tp / n_pred if n_pred else 0.0
    R = tp / n_gt if n_gt else 0.0
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)


def event_metrics(preds, gts, keep, conf, iou_thr, cls=None, class_aware=False):
    tp = n_pred = n_gt = 0
    for s in keep:
        gl = gts[s] if cls is None else [g for g in gts[s] if g[0] == cls]
        pl = [p for p in preds.get(s, []) if p[1] >= conf and (cls is None or p[0] == cls)]
        n_gt += len(gl)
        n_pred += len(pl)
        tp += len(match(pl, gl, iou_thr, class_aware))
    P, R, F = prf(tp, n_pred, n_gt)
    return {"P": P, "R": R, "F1": F, "tp": tp, "n_pred": n_pred, "n_gt": n_gt}


def window_metrics(preds, gts, keep, conf, cls=None):
    tp = fp = fn = tn = 0
    for s in keep:
        g = any(cls is None or x[0] == cls for x in gts[s])
        p = any(x[1] >= conf and (cls is None or x[0] == cls) for x in preds.get(s, []))
        tp += g and p
        fn += g and not p
        fp += p and not g
        tn += not g and not p
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {"F1": f1, "sens": sens, "spec": spec, "prec": prec,
            "n_pos": tp + fn, "n_neg": tn + fp}


def classification(preds, gts, keep, conf, iou_thr):
    """Of events the detector located (class-agnostic match), how often is the
    predicted group right? Overall and per true group."""
    right = total = 0
    per = {c: [0, 0] for c in range(len(CLASSES))}
    for s in keep:
        pl = [p for p in preds.get(s, []) if p[1] >= conf]
        gl = gts[s]
        for gi, pj in match(pl, gl, iou_thr, class_aware=False):
            gc = gl[gi][0]
            ok = pl[pj][0] == gc
            right += ok
            total += 1
            per[gc][0] += ok
            per[gc][1] += 1
    return {"overall": right / total if total else 0.0, "n_located": total,
            "per_group": {CLASSES[c]: (v[0] / v[1] if v[1] else None) for c, v in per.items()}}


def fold_metrics(k, annotated, exp=None, dset=None):
    """exp defaults to the baseline merged4s_cv{k}. Any arm trained on fold k is
    scored on the SAME baseline test split (yolo_dataset_merged4s_clean_fold{k})."""
    exp = exp or "merged4s_cv%d" % k
    preds, gts = ef.infer(exp, dset or "yolo_dataset_merged4s_clean_fold%d" % k,
                          "eval_foldcache_rebuild_%s.pkl" % exp)
    keep = [s for s in gts if s[:s.rfind("_")] in annotated]
    allw = list(gts)
    m = {"fold": k, "exp": exp, "n_test_images": len(allw), "n_annotated_images": len(keep)}
    # firing on never-read recordings: nobody can say if these are events, so
    # it is reported as a rate, not scored (2026-11-28, for the no-neg arm)
    unread = [s for s in gts if s[:s.rfind("_")] not in annotated]
    nd = sum(1 for s in unread for x in preds.get(s, []) if x[1] >= CONF_EVENT)
    m["unread"] = {"n_windows": len(unread), "n_det": nd,
                   "det_per_hour": nd / (len(unread) * 4.0 / 3600) if unread else 0.0,
                   "windows_flagged": sum(1 for s in unread if any(x[1] >= CONF_WIN for x in preds.get(s, [])))
                                      / len(unread) if unread else 0.0}
    m["event"] = event_metrics(preds, gts, keep, CONF_EVENT, IOU)
    m["window"] = window_metrics(preds, gts, keep, CONF_WIN)
    m["event_per_group"] = {CLASSES[c]: event_metrics(preds, gts, keep, CONF_EVENT, IOU, cls=c, class_aware=True)
                            for c in range(3)}
    m["window_per_group"] = {CLASSES[c]: window_metrics(preds, gts, keep, CONF_WIN, cls=c) for c in range(3)}
    m["event_class_aware"] = event_metrics(preds, gts, keep, CONF_EVENT, IOU, class_aware=True)
    m["event_iou50"] = event_metrics(preds, gts, keep, CONF_EVENT, 0.50)
    m["classification"] = classification(preds, gts, keep, CONF_EVENT, IOU)
    m["window_full_split"] = window_metrics(preds, gts, allw, CONF_WIN)
    m["event_conf_sweep"] = {c: event_metrics(preds, gts, keep, c, IOU)["F1"] for c in (0.10, 0.15, 0.20, 0.25)}
    rj = "%s_results.json" % exp
    if os.path.exists(rj):
        m["yolo_test"] = json.load(open(rj)).get("test")
    return m


def show_fold(m, p):
    e, w = m["event"], m["window"]
    p("=" * 78)
    p("FOLD %d  %s   test images %d (annotated %d)" % (m["fold"], m.get("exp", ""), m["n_test_images"], m["n_annotated_images"]))
    p("=" * 78)
    p("MAIN  event-level F1  (conf 0.15, tIoU>=0.30): %.4f   P %.3f  R %.3f" % (e["F1"], e["P"], e["R"]))
    p("MAIN  window-level F1 (conf 0.08)            : %.4f   sens %.3f  spec %.3f  prec %.3f"
      % (w["F1"], w["sens"], w["spec"], w["prec"]))
    p("")
    p("%-13s | %-27s | %-34s | %s" % ("group", "EVENT F1 (P / R)", "WINDOW F1 (sens / spec / prec)", "AP50"))
    for c in CLASSES:
        ge, gw = m["event_per_group"][c], m["window_per_group"][c]
        ap = (m.get("yolo_test") or {}).get("per_class_AP50", {}).get(c)
        p("%-13s | %.4f (%.3f / %.3f)       | %.4f (%.3f / %.3f / %.3f)      | %s"
          % (c, ge["F1"], ge["P"], ge["R"], gw["F1"], gw["sens"], gw["spec"], gw["prec"],
             "%.3f" % ap if ap is not None else "-"))
    p("")
    cl = m["classification"]
    p("class-aware event F1 (all groups)      : %.4f" % m["event_class_aware"]["F1"])
    p("event F1 at tIoU >= 0.50               : %.4f" % m["event_iou50"]["F1"])
    p("classification acc. on located events  : %.1f%%  (%s)  n=%d"
      % (100 * cl["overall"], " / ".join("%s %s" % (c[:4], "n/a" if v is None else "%.1f%%" % (100 * v)) for c, v in cl["per_group"].items()),
         cl["n_located"]))
    wf = m["window_full_split"]
    p("window F1, FULL split (incl. unread)   : %.4f   sens %.3f  spec %.3f" % (wf["F1"], wf["sens"], wf["spec"]))
    p("event F1 vs conf                       : " + "  ".join("%.2f->%.4f" % (c, v) for c, v in m["event_conf_sweep"].items()))
    u = m.get("unread")
    if u:
        p("never-read recordings: %.1f detections/hour (conf 0.15), %.1f%% of windows flagged (conf 0.08)"
          % (u["det_per_hour"], 100 * u["windows_flagged"]))
    y = m.get("yolo_test")
    if y:
        p("YOLO test  mAP50 %.4f  mAP50-95 %.4f  P %.3f  R %.3f"
          % (y["mAP50"], y["mAP50-95"], y["precision"], y["recall"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    man = json.load(open("eeg_data/merged_manifest.json"))
    annotated = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    folds = [a.fold] if a.fold is not None else list(range(5))
    lines = []
    p = lambda s="": (print(s, flush=True), lines.append(s))
    res = {}
    for k in folds:
        try:
            res[k] = fold_metrics(k, annotated)
        except SystemExit as e:
            p("fold %d skipped: %s" % (k, e))
            continue
        show_fold(res[k], p)
    if len(res) >= 2:
        def ms(f):
            v = [f(m) for m in res.values()]
            return "%.4f +- %.4f" % (statistics.mean(v), statistics.stdev(v))
        p("=" * 78)
        p("MEAN OVER %d FOLDS  (new data version - see STATUS.md)" % len(res))
        p("=" * 78)
        p("MAIN  event-level F1  : " + ms(lambda m: m["event"]["F1"]))
        p("MAIN  window-level F1 : " + ms(lambda m: m["window"]["F1"]))
        for c in CLASSES:
            p("  %-12s event F1 %s   window F1 %s" % (c, ms(lambda m: m["event_per_group"][c]["F1"]),
                                                    ms(lambda m: m["window_per_group"][c]["F1"])))
        p("class-aware event F1  : " + ms(lambda m: m["event_class_aware"]["F1"]))
        p("classification acc.   : " + ms(lambda m: m["classification"]["overall"]))
        if all(m.get("yolo_test") for m in res.values()):
            p("mAP50                 : " + ms(lambda m: m["yolo_test"]["mAP50"]))
            p("mAP50-95              : " + ms(lambda m: m["yolo_test"]["mAP50-95"]))
        p("\nOld data version, for context only (NOT like-for-like): event F1 0.6180,"
          " window F1 0.849, mAP50 0.371")
    out = "fold_metrics_results.json" if a.all or len(folds) > 1 else "fold_metrics_fold%d.json" % folds[0]
    json.dump(res, open(out, "w"), indent=1)
    open(out.replace(".json", ".log").replace("_results", ""), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
