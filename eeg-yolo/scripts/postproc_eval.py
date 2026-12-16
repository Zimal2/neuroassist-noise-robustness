"""
POST-PROCESSING IDEAS 1-3 (no training, saved predictions only)     (2026-12-12)
==============================================================================
Reads the cached TEST predictions of baseline / hneg / tuev (hneg + TUEV) and
changes nothing on disk except postproc_eval.log/.json.

 1. ENSEMBLE hneg + tuev, per fold (both models never trained on that fold):
      union  - all boxes of both models, class-aware NMS IoU 0.6, keep max score
      wbf    - weighted box fusion: same-class boxes of the 2 models with IoU >= 0.55
               are averaged (score-weighted); fused score = sum of scores / 2,
               so a box only one model draws keeps half its score
 2. JOIN BOXES on the RECORDING TIMELINE (grid windows only; annotated recordings).
    Per-window scoring cuts every event at the 4 s window edge and counts one long
    model box over several short labelled spikes as misses. Both the true labels
    and the model boxes are moved to recording seconds and joined the SAME way:
      timeline-raw    no joining (reference for the two below)
      timeline-edge   same-group pieces that touch/overlap are joined (edge cuts)
      timeline-1s     same-group pieces closer than 1.0 s are joined (spike runs)
    Only contiguous windows can join (annotated recordings keep every event window,
    background windows are a 10% sample). This is a DIFFERENT METRIC from the
    headline event F1: compare models within a column, not across to old numbers.
 3. THRESHOLDS chosen CROSS-FOLD (fold k uses thresholds tuned on the other 4
    folds - never on its own test data): one global threshold, and one per group.
    Event threshold maximises event F1, window threshold maximises window F1.

Standard per-window metrics as fold_metrics: event F1 class-agnostic tIoU >= 0.30
on annotated-recording windows; window F1 any group; false alarms per hour on
NMT-4K normal-recording windows. TUEV: Epileptiform event / window F1 on the 80
eval-half recordings (PLED windows out), as eval_tuev.py.
"""
import json, pickle, statistics
from collections import defaultdict
import eval_noneg_folds as ef
import fold_metrics as F

WIN = 4.0
GRID = [round(x / 100, 2) for x in range(3, 51)]            # global threshold
PGRID = [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.18, 0.21, 0.25, 0.30, 0.35, 0.40]   # per group
rid_of = lambda s: s[:s.rfind("_")]
L = []
p = lambda s="": (print(s, flush=True), L.append(s))


def load(path):
    c = pickle.load(open(path, "rb"))
    c = c[0] if isinstance(c, tuple) else c
    return {s: [b for b in v if b[1] >= 0.03] for s, v in c.items()}


def iou2(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def union_nms(A, B, thr=0.6):
    out = {}
    for s in set(A) | set(B):
        bx = sorted(A.get(s, []) + B.get(s, []), key=lambda b: -b[1])
        keep = []
        for b in bx:
            if all(k[0] != b[0] or iou2(k[2], b[2]) < thr for k in keep):
                keep.append(b)
        out[s] = keep
    return out


def wbf(A, B, thr=0.55):
    out = {}
    for s in set(A) | set(B):
        cl = []                                   # [cls, [(score, box)], fused box]
        for b in sorted(A.get(s, []) + B.get(s, []), key=lambda b: -b[1]):
            best, bv = None, thr
            for c in cl:
                if c[0] == b[0]:
                    v = iou2(c[2], b[2])
                    if v >= bv:
                        best, bv = c, v
            if best is None:
                cl.append([b[0], [(b[1], b[2])], b[2]])
            else:
                best[1].append((b[1], b[2]))
                w = sum(x[0] for x in best[1])
                best[2] = tuple(sum(x[0] * x[1][i] for x in best[1]) / w for i in range(4))
        out[s] = [(c[0], min(sum(x[0] for x in c[1][:2]) / 2.0, 1.0), c[2]) for c in cl]
    return out


def thr_of(t, c):
    return t[c] if isinstance(t, (list, tuple)) else t


def filt(pl, t):
    return [b for b in pl if b[1] >= thr_of(t, b[0])]


def ev(pr, g, keep, t, cls=None, aware=False):
    tp = npred = ngt = 0
    for s in keep:
        gl = g[s] if cls is None else [x for x in g[s] if x[0] == cls]
        pl = filt(pr.get(s, []), t)
        if cls is not None:
            pl = [b for b in pl if b[0] == cls]
        ngt += len(gl); npred += len(pl); tp += len(F.match(pl, gl, F.IOU, aware))
    P, R, F1 = F.prf(tp, npred, ngt)
    return {"P": P, "R": R, "F1": F1, "tp": tp, "n_gt": ngt, "n_pred": npred}


def win(pr, g, keep, t, cls=None):
    tp = fp = fn = tn = 0
    for s in keep:
        gg = any(cls is None or x[0] == cls for x in g[s])
        pp = any(cls is None or b[0] == cls for b in filt(pr.get(s, []), t))
        tp += gg and pp; fn += gg and not pp; fp += pp and not gg; tn += not gg and not pp
    sens = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    return {"F1": 2 * prec * sens / (prec + sens) if prec + sens else 0.0, "sens": sens,
            "spec": tn / (tn + fp) if tn + fp else 0.0}


def fa(pr, nrm, t):
    return sum(len(filt(pr.get(s, []), t)) for s in nrm) / (len(nrm) * WIN / 3600)


def timeline(pr, g, keep, t, gap):
    """event P/R/F1 on recording seconds; gap None = no joining, else join same-group
    pieces with gap <= gap s (contiguous grid windows only)."""
    per = defaultdict(list)
    for s in keep:
        tag = s[s.rfind("_") + 1:]
        if tag[0] == "w":
            per[rid_of(s)].append((int(tag[1:]), s))

    def segs(items):                               # -> runs of contiguous windows
        runs, cur = [], []
        for w, s in sorted(items):
            if cur and w != cur[-1][0] + 1:
                runs.append(cur); cur = []
            cur.append((w, s))
        return runs + ([cur] if cur else [])

    def join(iv):
        if gap is None:
            return iv
        out = []
        for c in range(3):
            for x in sorted(i for i in iv if i[0] == c):
                if out and out[-1][0] == c and x[1] <= out[-1][2] + gap + 1e-6:
                    out[-1] = (c, out[-1][1], max(out[-1][2], x[2]), max(out[-1][3], x[3]))
                else:
                    out.append(x)
        return out

    tp = npred = ngt = 0
    for r, items in per.items():
        for run in segs(items):
            gi, pi = [], []
            for w, s in run:
                t0 = w * WIN
                gi += [(c, t0 + b[0] * WIN, t0 + b[2] * WIN, 1.0) for c, b in g[s]]
                pi += [(b[0], t0 + b[2][0] * WIN, t0 + b[2][2] * WIN, b[1]) for b in filt(pr.get(s, []), t)]
            gl = [(c, (a, 0, b, 1)) for c, a, b, _ in join(gi)]
            pl = [(c, sc, (a, 0, b, 1)) for c, a, b, sc in join(pi)]
            ngt += len(gl); npred += len(pl); tp += len(F.match(pl, gl, F.IOU, False))
    P, R, F1 = F.prf(tp, npred, ngt)
    return {"P": P, "R": R, "F1": F1}


def tune(cache_list, metric):
    """cache_list: [(pr, g, keep)] of the OTHER folds. Returns (global thr, per-group thrs)."""
    def score(t):
        if metric == "event":
            tp = npred = ngt = 0
            for pr, g, keep in cache_list:
                m = ev(pr, g, keep, t); tp += m["tp"]; ngt += m["n_gt"]; npred += m["n_pred"]
            return F.prf(tp, npred, ngt)[2]
        return statistics.mean(win(pr, g, keep, t)["F1"] for pr, g, keep in cache_list)
    gbest = max(GRID, key=score)
    pc = [gbest] * 3
    for c in range(3):                             # one round of coordinate ascent
        pc[c] = max(PGRID + [gbest], key=lambda v: score(pc[:c] + [v] + pc[c + 1:]))
    return gbest, tuple(pc)


def main():
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    ann = {k for k, r in man.items() if r["csv"]}
    tmeta = {w["stub"]: w for r in json.load(open("tuev_ext/windows.json")) if r["split"] == "eval" for w in r["windows"]}
    D = {}                                         # D[method][k] = (pr, g, keep, nrm, tpr, tg, tkeep)
    for k in range(5):
        base = load("eval_foldcache_rebuild_merged4s_cv%d.pkl" % k)
        hn = load("eval_foldcache_rebuild_merged4s_hneg_cv%d.pkl" % k)
        tv = load("eval_foldcache_rebuild_merged4s_tuev_cv%d.pkl" % k)
        _p, g = ef.infer("merged4s_hneg_cv%d" % k, "yolo_dataset_merged4s_clean_fold%d" % k,
                         "eval_foldcache_rebuild_merged4s_hneg_cv%d.pkl" % k)
        keep = [s for s in g if rid_of(s) in ann]
        nrm = [s for s in g if rid_of(s) not in ann and man[rid_of(s)]["source"] == "nmt4k"]
        tb = load("tuev_ext/cache_merged4s_cv%d.pkl" % k)
        th = load("tuev_ext/cache_merged4s_hneg_cv%d.pkl" % k)
        tt = load("tuevtrain_cache/merged4s_tuev_cv%d.pkl" % k)
        _p, tg = ef.infer("merged4s_hneg_cv%d" % k, "tuev_ext/yolo_dataset", "tuev_ext/cache_merged4s_hneg_cv%d.pkl" % k)
        tkeep = [s for s in tg if s in tmeta and not tmeta[s]["pled"]]
        for name, pr, tpr in (("baseline", base, tb), ("hneg", hn, th), ("hneg+TUEV", tv, tt),
                              ("ensemble union", union_nms(hn, tv), union_nms(th, tt)),
                              ("ensemble wbf", wbf(hn, tv), wbf(th, tt))):
            D.setdefault(name, {})[k] = (pr, g, keep, nrm, tpr, tg, tkeep)
        print("fold %d loaded" % k, flush=True)

    R = {}
    for name, folds in D.items():
        rows = defaultdict(list)
        for k, (pr, g, keep, nrm, tpr, tg, tkeep) in folds.items():
            others = [(folds[j][0], folds[j][1], folds[j][2]) for j in folds if j != k]
            eg, ec = tune(others, "event")
            wg, wc = tune(others, "window")
            for mode, te, tw in (("fixed 0.15/0.08", 0.15, 0.08), ("tuned global", eg, wg), ("tuned per group", ec, wc)):
                e = ev(pr, g, keep, te); w = win(pr, g, keep, tw)
                tl = {gname: timeline(pr, g, keep, te, gap) for gname, gap in (("raw", None), ("edge", 0.0), ("1s", 1.0))}
                te_, tw_ = ev(tpr, tg, tkeep, te, 0, True), win(tpr, tg, tkeep, tw, 0)
                rows[mode].append(dict(
                    R=e["R"], P=e["P"], F1=e["F1"], missed=e["n_gt"] - e["tp"], wF1=w["F1"], wsens=w["sens"], wspec=w["spec"],
                    fa=fa(pr, nrm, te),
                    grp={F.CLASSES[c]: (ev(pr, g, keep, te, c, True)["F1"], win(pr, g, keep, tw, c)["F1"]) for c in range(3)},
                    tl={x: tl[x]["F1"] for x in tl}, tlR={x: tl[x]["R"] for x in tl},
                    tuev_F1=te_["F1"], tuev_R=te_["R"], tuev_wF1=tw_["F1"], te=te, tw=tw))
        R[name] = rows
        print("%s done" % name, flush=True)

    mu = statistics.mean
    names = list(R)
    for mode in ("fixed 0.15/0.08", "tuned global", "tuned per group"):
        p("=" * 122)
        p("THRESHOLDS: %s   (NMT 5-fold test, mean over folds; tuned = chosen on the other 4 folds)" % mode)
        p("=" * 122)
        p("%-36s" % "" + "".join("%17s" % n for n in names))
        def row(lab, f, fmt="%.4f"):
            p("%-36s" % lab + "".join("%17s" % (fmt % f(R[n][mode])) for n in names))
        row("event recall", lambda v: mu(x["R"] for x in v))
        row("missed events (sum)", lambda v: sum(x["missed"] for x in v), "%d")
        row("event precision", lambda v: mu(x["P"] for x in v))
        row("EVENT F1", lambda v: mu(x["F1"] for x in v))
        row("WINDOW F1", lambda v: mu(x["wF1"] for x in v))
        row("window sensitivity", lambda v: mu(x["wsens"] for x in v))
        row("window specificity", lambda v: mu(x["wspec"] for x in v))
        row("false alarms / hour (normal)", lambda v: mu(x["fa"] for x in v), "%.1f")
        for c in F.CLASSES:
            row("%s event F1" % c, lambda v: mu(x["grp"][c][0] for x in v))
            row("%s window F1" % c, lambda v: mu(x["grp"][c][1] for x in v))
        p("-- idea 2: event F1 on the recording timeline (different metric; grid windows)")
        row("timeline, no joining", lambda v: mu(x["tl"]["raw"] for x in v))
        row("timeline, join edge cuts", lambda v: mu(x["tl"]["edge"] for x in v))
        row("timeline, join gaps <= 1 s", lambda v: mu(x["tl"]["1s"] for x in v))
        row("   recall, join gaps <= 1 s", lambda v: mu(x["tlR"]["1s"] for x in v))
        p("-- TUEV eval half (Epileptiform)")
        row("TUEV event recall", lambda v: mu(x["tuev_R"] for x in v))
        row("TUEV event F1", lambda v: mu(x["tuev_F1"] for x in v))
        row("TUEV window F1", lambda v: mu(x["tuev_wF1"] for x in v))
        if mode != "fixed 0.15/0.08":
            for n in names:
                p("   %-16s event thr per fold %s | window thr %s" % (n, [x["te"] for x in R[n][mode]], [x["tw"] for x in R[n][mode]]))
        p("")
    json.dump(R, open("postproc_eval.json", "w"), indent=1, default=str)
    open("postproc_eval.log", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
