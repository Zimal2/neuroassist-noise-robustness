import json, statistics, sys
sys.path.insert(0, ".")
import eval_noneg_folds as ef, fold_metrics as F
man = json.load(open("eeg_data/merged_manifest.json")); ann = {r["rec_id"] for r in man["recordings"] if r["csv"]}
rid = lambda s: s[:s.rfind("_")]
def load(k, e):
    pr, g = ef.infer(e, "yolo_dataset_merged4s_clean_fold%d" % k, "eval_foldcache_rebuild_%s.pkl" % e)
    keep = [s for s in g if rid(s) in ann]; un = [s for s in g if rid(s) not in ann]
    return pr, g, keep, un
def at(d, c):
    pr, g, keep, un = d; ev = F.event_metrics(pr, g, keep, c, F.IOU)
    fa = sum(1 for s in un for b in pr.get(s, []) if b[1] >= c) / (len(un) * 4 / 3600)
    return ev["R"], ev["P"], ev["F1"], fa
grid = [x / 1000 for x in range(30, 301, 5)]
for tag, runs in (("5-fold", [(k, "merged4s_cv%d" % k, "merged4s_hneg_cv%d" % k) for k in range(5)]),
                  ("fold4 seeds", [(4, b, h) for b, h in zip(["merged4s_cv4", "merged4s_s101_cv4", "merged4s_s202_cv4"],
                                                             ["merged4s_hneg_cv4", "merged4s_hneg_s101_cv4", "merged4s_hneg_s202_cv4"])])):
    H, Bq, Bt = [], [], []
    for k, b, h in runs:
        db, dh = load(k, b), load(k, h)
        rh = at(dh, 0.15); H.append(rh)
        c = min(grid, key=lambda t: abs(at(db, t)[0] - rh[0])); Bq.append(at(db, c) + (c,))
    m = lambda L, i: statistics.mean(x[i] for x in L)
    print(tag)
    print("  hneg @0.15            recall %.4f  precision %.4f  event F1 %.4f  FA/h %.1f" % tuple(m(H, i) for i in range(4)))
    print("  baseline @%.3f (same recall) recall %.4f  precision %.4f  event F1 %.4f  FA/h %.1f" % ((m(Bq, 4),) + tuple(m(Bq, i) for i in range(4))))
