"""
MULTI-READER EVALUATION  (2026-08-22)
=====================================
89 recordings exist in BOTH corpora and were annotated INDEPENDENTLY by two
readers. That gives the one thing a single-reference score cannot: a human bar.

We score, on exactly the same recordings and with exactly the same rule:

    model vs reader A        model vs reader B        READER A vs READER B

If the model matches each reader about as well as they match each other, the
gap to 1.0 is the readers disagreeing, not the model failing. That is a claim a
single-reference mAP can never support, and it is the standard way to report
against noisy multi-reader ground truth.

Also reported:
  * model vs UNION     (either reader marked it)  - the lenient target
  * model vs CONSENSUS (both readers marked it)   - the clean target

No GPU. Predictions come from the existing conf_sweep caches; `t0` from the
window index maps them back to absolute recording seconds.

Two normalisations, both applied to every source equally:
  1. Readers mark one discharge once PER CHANNEL GROUP, and the two readers name
     different channel sets. Overlapping same-class rows are merged into one
     event before scoring, or the counts measure annotation style, not agreement.
  2. An event straddling a window boundary is predicted twice. Predictions are
     merged the same way, per recording, in absolute time.

Usage:  python3 multireader_eval.py [--conf 0.15]
Output: multireader_results.json
"""
import argparse, csv, glob, json, os, pickle, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loadWindows as LW
import build_merged_dataset as BMD

WINDOW_SEC = 4.0
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
OLD_CSV_DIR = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/csv"
NMT4K = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG"
TIME = re.compile(r"^\s*(\d{1,2}):(\d{1,2}):(\d{1,2})(?::(\d{1,3}))?\s*$")
MERGE_GAP = 0.25


def secs(t):
    m = TIME.match(str(t).strip()) if t is not None else None
    if not m:
        return None
    h, mi, s, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + (int(ms) / 1000 if ms else 0)


def group_of(fine):
    return BMD.GROUP_OF.get(fine)


def read_reader(csv_path, use_processed):
    """-> [(t0, t1, group)] in seconds from recording start."""
    try:
        rows = list(csv.DictReader(open(csv_path, newline="", errors="ignore")))
    except OSError:
        return []
    if not rows:
        return []
    fs = secs(rows[0].get("File Start"))
    if fs is None:
        return []
    # NMT-4K's raw `Start time` is an hour off on 34 files; `Processed` matches
    # the beg/end sample indices exactly. See PROJECT_NOTES.md 5.1b.
    sc = "Processed Start Time" if use_processed and "Processed Start Time" in rows[0] else "Start time"
    ec = "Processed Stop Time" if use_processed and "Processed Stop Time" in rows[0] else "End time"
    out = []
    for r in rows:
        a, b = secs(r.get(sc)), secs(r.get(ec))
        if a is None or b is None:
            continue
        g = group_of(LW.normalize_label(r.get("Comment")))
        if g is None:
            continue
        t0, t1 = sorted((a - fs, b - fs))
        out.append((t0, t1, g))
    return out


def merge(evs, gap=MERGE_GAP):
    """Collapse overlapping/adjacent same-class events into one."""
    out = []
    for t0, t1, g in sorted(evs):
        prev = next((o for o in reversed(out) if o[2] == g), None)
        if prev is not None and t0 - prev[1] <= gap:
            prev[1] = max(prev[1], t1)
        else:
            out.append([t0, t1, g])
    return [tuple(o) for o in out]


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    inter = max(0.0, hi - lo)
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def score(pred, gt, thr, agnostic=False):
    """Greedy best-overlap matching. thr=None -> any overlap."""
    used, tp = set(), 0
    for p in sorted(pred, key=lambda x: x[0]):
        best, bs = None, 0.0
        for i, g in enumerate(gt):
            if i in used or (not agnostic and g[2] != p[2]):
                continue
            s = tiou(p, g)
            ok = (s > 0) if thr is None else (s >= thr)
            if ok and s > bs:
                best, bs = i, s
        if best is not None:
            used.add(best)
            tp += 1
    P = tp / len(pred) if pred else 0.0
    R = tp / len(gt) if gt else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    return dict(tp=tp, n_pred=len(pred), n_gt=len(gt), P=P, R=R, F1=F)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.15)
    a = ap.parse_args()

    print(__doc__.split("Usage:")[0])
    # ---------------------------------------------------------- window -> time
    W = json.load(open("eeg_data/merged_annotations4s_clean.json"))["windows"]
    stub_t0 = {w["stub"]: (w["rec_id"], w["t0"]) for w in W}
    print("windows indexed:", len(stub_t0))

    # ---------------------------------------------------------- predictions
    preds = {}
    for k in range(5):
        p = "conf_sweep_cache_fold%d.pkl" % k
        if not os.path.exists(p):
            continue
        pr, _ = pickle.load(open(p, "rb"))
        for stub, dets in pr.items():
            rt = stub_t0.get(stub)
            if not rt:
                continue
            rid, t0 = rt
            for cls, sc, box in dets:
                if sc < a.conf:
                    continue
                preds.setdefault(rid, []).append(
                    (t0 + box[0] * WINDOW_SEC, t0 + box[2] * WINDOW_SEC, NAMES[cls]))
    print("recordings with predictions:", len(preds))

    MAN = {r["rec_id"]: r for r in
           json.load(open("eeg_data/merged_manifest.json"))["recordings"]}

    # ---------------------------------------------------------- the 89 pairs
    v = json.load(open("eeg_data/verified_duplicates.json"))
    pairs = [p for kk in v for p in v[kk].get("dup", [])]
    rows, skipped = [], 0
    for old, new, corr, split, lab in pairs:
        oc = os.path.join(OLD_CSV_DIR, "%d.csv" % int(old))
        nc = None
        for d in ("train", "evaluation"):
            q = "%s/%s/abnormal/annotations/%s.csv" % (NMT4K, d, new)
            if os.path.exists(q):
                nc = q
        if not (os.path.exists(oc) and nc and new in preds):
            skipped += 1
            continue
        A = merge(read_reader(oc, False))
        B = merge(read_reader(nc, True))
        if not A or not B:
            skipped += 1
            continue
        rows.append(dict(rec=new, A=A, B=B, M=merge(preds[new]),
                         dur=MAN[new]["duration_sec"]))
    print("dual-annotated recordings scored:", len(rows), "| skipped:", skipped)

    # union / consensus
    for r in rows:
        r["U"] = merge(r["A"] + r["B"])
        cons = []
        for g in r["A"]:
            m = [h for h in r["B"] if h[2] == g[2] and tiou(g, h) > 0]
            if m:
                best = max(m, key=lambda h: tiou(g, h))
                cons.append((max(g[0], best[0]), min(g[1], best[1]), g[2]))
        r["C"] = merge(cons)

    CRIT = [("temporal IoU >= 0.5", 0.5), ("temporal IoU >= 0.3", 0.3), ("any overlap", None)]

    # ---- chance baseline -------------------------------------------------
    # Events are dense (readers cover 11-13% of every recording), so two sets of
    # marks overlap often by luck alone. Circularly shifting one set inside its
    # own recording destroys the alignment but preserves the event count, the
    # durations and the class mix - so it measures exactly that luck. Without
    # this, "any overlap" F1 looks respectable at pure chance.
    import random as _rnd
    _rnd.seed(0)

    def _shift(evs, D, d):
        return merge([((t0 + d) % D, (t0 + d) % D + (t1 - t0), g) for t0, t1, g in evs])

    def _pooled(pairs_, thr):
        tp = np_ = ng = 0
        for pr_, gt_ in pairs_:
            s = score(pr_, gt_, thr)
            tp += s["tp"]; np_ += s["n_pred"]; ng += s["n_gt"]
        P = tp / np_ if np_ else 0.0
        R = tp / ng if ng else 0.0
        return 2 * P * R / (P + R) if P + R else 0.0

    def chance(pk, gk, thr, n_iter=20):
        vals = []
        for _ in range(n_iter):
            vals.append(_pooled([(_shift(r[pk], r["dur"], _rnd.uniform(0, r["dur"])), r[gk])
                                 for r in rows], thr))
        return sum(vals) / len(vals)

    COMPARISONS = [
        ("model vs reader A", "M", "A"), ("model vs reader B", "M", "B"),
        ("READER A vs READER B", "A", "B"),
        ("model vs UNION (either)", "M", "U"),
        ("model vs CONSENSUS (both)", "M", "C"),
    ]
    results = {}
    for cname, thr in CRIT:
        print("\n" + "=" * 78)
        print("CRITERION: %s        (3 groups, conf %.2f)" % (cname, a.conf))
        print("=" * 78)
        print("  %-28s %7s %7s %8s %8s %8s %8s %8s"
              % ("", "n_pred", "n_gt", "P", "R", "F1", "chance", "lift"))
        results[cname] = {}
        for label, pk, gk in COMPARISONS:
            pred = [e for r in rows for e in r[pk]]
            gt = [e for r in rows for e in r[gk]]
            # pool per recording so events never match across recordings
            tp = np_ = ng = 0
            for r in rows:
                s = score(r[pk], r[gk], thr)
                tp += s["tp"]; np_ += s["n_pred"]; ng += s["n_gt"]
            P = tp / np_ if np_ else 0.0
            R = tp / ng if ng else 0.0
            F = 2 * P * R / (P + R) if P + R else 0.0
            results[cname][label] = dict(tp=tp, n_pred=np_, n_gt=ng, P=P, R=R, F1=F)
            ch = chance(pk, gk, thr)
            lift = F / ch if ch else float("inf")
            results[cname][label]["chance_F1"] = ch
            results[cname][label]["lift"] = lift
            star = "  <-- HUMAN BAR" if label.startswith("READER") else ""
            print("  %-28s %7d %7d %8.3f %8.3f %8.3f %8.3f %7.1fx%s"
                  % (label, np_, ng, P, R, F, ch, lift, star))

    json.dump({"conf": a.conf, "n_recordings": len(rows), "results": results},
              open("multireader_results.json", "w"), indent=1)
    print("\nwrote multireader_results.json")


if __name__ == "__main__":
    main()
