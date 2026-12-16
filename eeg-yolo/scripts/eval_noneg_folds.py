"""
NO-NEG ACROSS ALL 5 FOLDS - does the fold-4 gain generalise?     (step 4 eval)
==============================================================================
Fold 4 gave +0.036 annotated detection F1 for dropping the 4,267 never-read
recordings from training (§6.2n). One fold is one fold. This scores baseline
vs no-neg on folds 0-3 as well, so the claim can be made on a 5-fold mean like
every other headline number in the project.

WHY THIS DOES NOT NEED THE READER. The metric here is detection F1 on
recordings a clinician actually annotated, where a false positive really is
one. That is measurable today. What still needs the reader is the separate
question of whether the arm's extra firing on NEVER-READ recordings is real
(§6.2n) - which decides which arm to ship, not whether this gain exists.

Identical code path to eval_noneg.py: conf 0.02 inference, NMS 0.6, max_det
300, class-agnostic one-to-one matching at temporal IoU >= 0.30, operating
point conf 0.15. Each arm is scored on ITS OWN fold's test split - the two arms
share that split exactly, since no-neg only ever filters TRAIN.

Usage:
  python3 eval_noneg_folds.py --fold 0      # score one fold; exit 3 if no-neg
                                            # is not ahead (a stopping rule)
  python3 eval_noneg_folds.py               # all folds + the 5-fold summary
Writes eval_noneg_folds_results.json and eval_noneg_folds.log.
"""
import argparse
import glob
import json
import os
import pickle
import statistics
import sys

import eval_noneg as en

RUNS = en.RUNS
IOU = 0.3
CONF = 0.15


def paths(fold, arm):
    """(experiment, dataset dir holding the test split, cache file)."""
    if arm == "baseline":
        exp = "merged4s_cv%d" % fold
    else:
        exp = "merged4s_noneg_cv%d" % fold
    # no-neg filters TRAIN only, so both arms are tested on the baseline split
    return exp, "yolo_dataset_merged4s_clean_fold%d" % fold, \
        "eval_foldcache_%s.pkl" % exp


def infer(exp, dset, cache):
    lbl = os.path.join(dset, "labels", "test")
    img = os.path.join(dset, "images", "test")
    stubs = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(img, "*.jpg")))
    if not stubs:
        raise SystemExit("no test images in %s" % img)
    gts = {s: en.load_gt(s, lbl) for s in stubs}
    if os.path.exists(cache):
        got = pickle.load(open(cache, "rb"))
        # accept both cache shapes: preds-only, and eval_noneg.py's (preds, gts)
        return (got[0] if isinstance(got, tuple) else got), gts
    from ultralytics import YOLO
    w = os.path.join(RUNS, "train_yolov8s_%s" % exp, "weights", "best.pt")
    if not os.path.exists(w):
        raise SystemExit("no weights: %s" % w)
    print("  inferring %s on %d images" % (exp, len(stubs)), flush=True)
    model = YOLO(w)
    preds = {}
    ps = [os.path.join(img, s + ".jpg") for s in stubs]

    def run(chunk):
        for p, r in zip(chunk, model.predict(source=chunk, save=False, conf=en.INFER_CONF,
                                             iou=en.IOU_NMS, max_det=en.MAX_DET,
                                             verbose=False, device=0)):
            preds[os.path.basename(p)[:-4]] = [
                (int(b.cls[0]), float(b.conf[0]), tuple(float(v) for v in b.xyxyn[0]))
                for b in r.boxes]

    bad = []
    for i in range(0, len(ps), en.BATCH):
        chunk = ps[i:i + en.BATCH]
        try:
            run(chunk)
        except Exception:
            # One truncated JPEG kills a whole batch (and, before this, the whole
            # run: fold 0 test carries mh_2021_0000634_w0033.jpg, "broken data
            # stream"). Retry the batch one image at a time and record the
            # unreadable ones; score_fold then drops them from BOTH arms, so the
            # comparison stays like-for-like.
            for q in chunk:
                try:
                    run([q])
                except Exception as e:
                    bad.append((os.path.basename(q), type(e).__name__))
    if bad:
        print("  ! %d unreadable image(s) skipped: %s"
              % (len(bad), ", ".join(b[0] for b in bad[:5])), flush=True)
    pickle.dump(preds, open(cache, "wb"))
    return preds, gts


def score_fold(fold, annotated):
    got = {}
    for arm in ("baseline", "noneg"):
        exp, dset, cache = paths(fold, arm)
        got[arm] = (exp,) + infer(exp, dset, cache)

    # An image that could not be read for one arm must not be scored for the
    # other, or its ground-truth boxes count as misses on one side only.
    common = set(got["baseline"][1]) & set(got["noneg"][1])
    gts_all = got["baseline"][2]
    dropped = len(gts_all) - len(common)
    if dropped:
        print("  ! %d image(s) excluded from BOTH arms (unreadable)" % dropped, flush=True)

    out = {"n_excluded": dropped}
    for arm in ("baseline", "noneg"):
        exp, preds, gts = got[arm]
        keep = {s for s in common if s[:s.rfind("_")] in annotated}
        out[arm] = dict(en.score(preds, gts, CONF, IOU, keep=keep),
                        exp=exp, n_test=len(common), n_annotated=len(keep))
    out["delta_F1"] = out["noneg"]["F1"] - out["baseline"]["F1"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None,
                    help="score one fold and exit 3 if no-neg is not ahead")
    args = ap.parse_args()

    man = json.load(open(en.MANIFEST))
    annotated = {r["rec_id"] for r in man["recordings"] if r["csv"]}

    if args.fold is not None:
        r = score_fold(args.fold, annotated)
        d = r["delta_F1"]
        print("=" * 66)
        print("FOLD %d SCREEN" % args.fold)
        print("=" * 66)
        print("  baseline  det F1 %.4f  (P %.3f R %.3f)"
              % (r["baseline"]["F1"], r["baseline"]["P"], r["baseline"]["R"]))
        print("  no-neg    det F1 %.4f  (P %.3f R %.3f)"
              % (r["noneg"]["F1"], r["noneg"]["P"], r["noneg"]["R"]))
        print("  delta            %+.4f      (fold 4 gave +0.0364)" % d)
        print("  VERDICT: %s" % ("CONTINUE - the gain shows on this fold too" if d > 0
                                 else "STOP - no-neg is not ahead here, the fold-4 "
                                      "gain may not generalise"))
        print("=" * 66)
        sys.exit(0 if d > 0 else 3)

    # A fold with no weights (or one that will not score) is REPORTED, not
    # fatal: four good folds beat crashing on the fifth after 20 h of training.
    res, L, missing = {}, [], []
    p = L.append
    for fold in range(5):
        print("=== fold %d ===" % fold, flush=True)
        try:
            res[fold] = score_fold(fold, annotated)
        except SystemExit as e:
            print("  ! fold %d skipped: %s" % (fold, e), flush=True)
            missing.append(fold)
        except Exception as e:
            print("  ! fold %d skipped: %s: %s" % (fold, type(e).__name__, e), flush=True)
            missing.append(fold)
    if not res:
        raise SystemExit("no fold could be scored")
    done = sorted(res)

    p("=" * 78)
    p("NO-NEG ACROSS 5 FOLDS - annotated detection F1, conf %.2f, temporal IoU >= %.2f"
      % (CONF, IOU))
    p("=" * 78)
    p("")
    p("%-6s %10s %10s %9s | %7s %7s %7s %7s"
      % ("fold", "baseline", "no-neg", "delta", "base P", "base R", "neg P", "neg R"))
    for f in done:
        b, n = res[f]["baseline"], res[f]["noneg"]
        p("%-6d %10.4f %10.4f %+9.4f | %7.3f %7.3f %7.3f %7.3f"
          % (f, b["F1"], n["F1"], res[f]["delta_F1"], b["P"], b["R"], n["P"], n["R"]))
    bs = [res[f]["baseline"]["F1"] for f in done]
    ns = [res[f]["noneg"]["F1"] for f in done]
    ds = [res[f]["delta_F1"] for f in done]
    p("")
    if missing:
        p("!! FOLDS MISSING: %s - these did not train, so the mean below is over"
          % ", ".join(str(m) for m in missing))
        p("   %d fold(s) only and is NOT the 5-fold number. Train them and re-run." % len(done))
        p("")
    p("MEAN OVER %d FOLD(S)" % len(done))
    _sd = (lambda v: statistics.stdev(v) if len(v) > 1 else 0.0)
    p("  baseline  %.4f +- %.4f" % (statistics.mean(bs), _sd(bs)))
    p("  no-neg    %.4f +- %.4f" % (statistics.mean(ns), _sd(ns)))
    sd = (lambda v: statistics.stdev(v) if len(v) > 1 else 0.0)
    p("  delta     %+.4f +- %.4f   (every fold positive: %s)"
      % (statistics.mean(ds), sd(ds), all(d > 0 for d in ds)))
    p("")
    p("The bar (SS 6.2j) is +0.020 detection F1. Folds are a stronger unit of")
    p("variation than seeds: these are different test recordings, not the same")
    p("ones re-shuffled. n=5 is still small - report the spread, not a p-value.")
    p("")
    p("STILL OPEN, and NOT answered here: whether this arm's extra firing on")
    p("never-read recordings is real. That needs the blind reader audit")
    p("(audit_windows/, see STATUS_negset_pilot.md) and decides which arm ships.")
    txt = "\n".join(L)
    print("\n" + txt)
    open("eval_noneg_folds.log", "w").write(txt + "\n")
    json.dump({"conf": CONF, "iou": IOU,
               "per_fold": {str(k): v for k, v in res.items()},
               "mean_baseline": statistics.mean(bs), "mean_noneg": statistics.mean(ns),
               "mean_delta": statistics.mean(ds),
               "folds_scored": done, "folds_missing": missing,
               "all_folds_positive": all(d > 0 for d in ds)},
              open("eval_noneg_folds_results.json", "w"), indent=1)
    print("\nwrote eval_noneg_folds.log and eval_noneg_folds_results.json")


if __name__ == "__main__":
    main()
