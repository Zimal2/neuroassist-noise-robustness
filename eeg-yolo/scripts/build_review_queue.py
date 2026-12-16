"""
UNCERTAINTY-GUIDED REVIEW QUEUE  (no GPU - uses the cached predictions)
======================================================================
Blind consensus re-reading of whole recordings spends the clinician's time
uniformly. This ranks the specific 4 s windows where a re-read is most likely
to change a label, so the same hours buy more.

Three categories, each a different kind of suspected label error:

  A. CONFIDENT FALSE POSITIVE - the model is sure an event is there and the
     reader marked nothing. Either the model is wrong, or the reader missed it.
     Given the model beats a second expert 6x (SS 6.2b), a fair share of these
     are missed annotations, and each one recovered is a real label fix.

  B. CONFIDENT MISS - the reader marked an event and the model, at its most
     permissive threshold, saw nothing at all. Suspect annotation.

  C. READER DISAGREEMENT - on the 88 doubly-annotated recordings, a window one
     reader marked and the other did not. Ground truth is genuinely unknown
     here, so adjudication is worth the most per minute.

Sorted so the clinician works highest-value first. Output is a CSV plus the
window stubs, ready to render into a review sheet.

Usage:  python3 build_review_queue.py [--top 300]
Output: review_queue.csv
"""
import argparse, csv, json, os, pickle, collections

NAMES = ["Epileptiform", "Slowing", "Low Voltage"]
HI, LO = 0.50, 0.02       # "model is sure" / "model saw nothing at all"


def tiou(a, b):
    lo, hi = max(a[0], b[0]), min(a[2], b[2])
    i = max(0.0, hi - lo)
    u = (a[2] - a[0]) + (b[2] - b[0]) - i
    return i / u if u > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=300)
    a = ap.parse_args()

    W = {w["stub"]: w for w in
         json.load(open("eeg_data/merged_annotations4s_clean.json"))["windows"]}
    rows = []
    for k in range(5):
        p = os.environ.get("EEG_CACHE_FMT", "conf_sweep_cache_fold%d.pkl") % k
        if not os.path.exists(p):
            continue
        got = pickle.load(open(p, "rb"))
        if isinstance(got, tuple):
            preds, gts = got
        else:  # preds-only cache (rebuild): labels from the split
            import eval_noneg_folds as ef
            preds, gts = ef.infer("merged4s_cv%d" % k, "yolo_dataset_merged4s_clean_fold%d" % k, p)
        for stub, gt in gts.items():
            info = W.get(stub)
            if not info:
                continue
            dets = preds.get(stub, [])
            gtb = [(g[0], g[1]) for g in gt]

            # A. confident prediction with no ground-truth match
            for cls, sc, box in dets:
                if sc < HI:
                    continue
                if not any(gc == cls and tiou(box, gb) >= 0.3 for gc, gb in gtb):
                    rows.append(dict(kind="A_confident_FP", score=round(sc, 3),
                                     rec=info["rec_id"], stub=stub,
                                     t0=info["t0"], cls=NAMES[cls],
                                     note="model sure, reader marked nothing"))
            # B. ground truth with no detection even at the permissive floor
            for gc, gb in gtb:
                if not any(c == gc and tiou(b, gb) > 0 for c, s, b in dets if s >= LO):
                    rows.append(dict(kind="B_confident_miss", score=1.0,
                                     rec=info["rec_id"], stub=stub,
                                     t0=info["t0"], cls=NAMES[gc],
                                     note="reader marked it, model saw nothing"))
    # C. reader-vs-reader disagreement on the doubly-annotated recordings
    try:
        import multireader_eval as M
        v = json.load(open("eeg_data/verified_duplicates.json"))
        pairs = [q for kk in v for q in v[kk].get("dup", [])]
        n_c = 0
        for old, new, corr, split, lab in pairs:
            oc = os.path.join(M.OLD_CSV_DIR, "%d.csv" % int(old))
            nc = None
            for d in ("train", "evaluation"):
                q = "%s/%s/abnormal/annotations/%s.csv" % (M.NMT4K, d, new)
                if os.path.exists(q):
                    nc = q
            if not (os.path.exists(oc) and nc):
                continue
            A = M.merge(M.read_reader(oc, False)); B = M.merge(M.read_reader(nc, True))
            for src, ev, other in (("readerA_only", A, B), ("readerB_only", B, A)):
                for t0, t1, g in ev:
                    if not any(h[2] == g and not (h[1] < t0 or h[0] > t1) for h in other):
                        rows.append(dict(kind="C_reader_disagree", score=1.0,
                                         rec=new, stub="", t0=round(t0, 2), cls=g,
                                         note=src)); n_c += 1
        print("category C (reader disagreements): %d" % n_c)
    except Exception as e:
        print("category C skipped: %s" % e)

    cnt = collections.Counter(r["kind"] for r in rows)
    print("\nreview candidates found:")
    for k, n in cnt.most_common():
        print("   %-20s %6d" % (k, n))

    # STRATIFY. Sorting purely by value put the whole top-300 inside 6
    # recordings - the clinician would re-read six files intensively instead of
    # sampling the corpus, and 300 labels from 6 patients tell you far less than
    # 300 from 150. So: fixed quota per category, and a cap per recording.
    QUOTA = {"C_reader_disagree": 0.40, "A_confident_FP": 0.40, "B_confident_miss": 0.20}
    PER_REC = 3
    keep, used = [], collections.Counter()
    for kind, frac in QUOTA.items():
        want = int(a.top * frac)
        pool = sorted([r for r in rows if r["kind"] == kind], key=lambda r: -r["score"])
        for r in pool:
            if len(keep) >= a.top:
                break
            if sum(1 for x in keep if x["kind"] == kind) >= want:
                break
            if used[r["rec"]] >= PER_REC:
                continue
            keep.append(r); used[r["rec"]] += 1
    keep.sort(key=lambda r: (r["kind"], r["rec"], r["t0"]))
    with open("review_queue.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "score", "rec", "stub", "t0", "cls", "note"])
        w.writeheader(); w.writerows(keep)
    print("\nwrote review_queue.csv (%d of %d, highest value first)" % (len(keep), len(rows)))
    print("recordings touched: %d" % len({r["rec"] for r in keep}))


if __name__ == "__main__":
    main()
