"""
EVALUATE THE NEGATIVE-SET ABLATION                               (step 3 eval)
=============================================================================
train_hardened.py --stage eval reports mAP only. The project's PRIMARY metrics
are detection F1 and window-level screening F1 (PROJECT_NOTES SS 6.2i), which
need a confidence sweep. This mirrors conf_sweep_4s.py exactly - same inference
floor, NMS IoU, max_det, matching rule and thresholds - so the numbers are
directly comparable to the existing fold-4 baseline.

TWO TEST VIEWS, and the second is the honest one:

  FULL      the unfiltered fold-4 test split, 46,299 images. Comparable to
            every number already recorded, but ~half its windows come from
            recordings nobody read - so a detection there is scored as a false
            positive whether or not an event is really present. An arm trained
            without false background will fire on exactly those windows, so
            this view is BIASED AGAINST the hypothesis.

  ANNOTATED the subset of test windows from recordings that were actually
            read, where a false positive really is one. This is where the
            comparison should be read. The baseline numbers are recomputed on
            the same subset from its own cache, so both arms are scored
            identically - no number is inherited from the notes.

Writes eval_noneg_cache_<exp>.pkl, eval_noneg_results.json, eval_noneg.log.
Touches no existing file.

Usage:
  python3 eval_noneg.py                      # all arms + baselines
  python3 eval_noneg.py --exps merged4s_noneg_cv4
"""

import argparse
import collections
import glob
import json
import os
import pickle

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
DSET_FULL = "yolo_dataset_merged4s_clean_fold4"
MANIFEST = "eeg_data/merged_manifest.json"
NAMES = ["Epileptiform", "Slowing", "Low Voltage"]

INFER_CONF = 0.02          # identical to conf_sweep_4s.py
IOU_NMS = 0.6
BATCH = 64
MAX_DET = 300
THRESHOLDS = [0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40]

ARMS = ["merged4s_noneg_cv4", "merged4s_noneg_s101_cv4", "merged4s_noneg_s202_cv4"]
# existing fold-4 baseline seeds - scored here from their own caches so that
# both arms go through identical code.
# Existing fold-4 baseline seeds. opt3_seed_ensemble.py already inferred all
# three at conf 0.02 / NMS IoU 0.60 / max_det default 300 on this exact test
# split - identical settings to this script - so they are reused rather than
# re-inferred. Those caches hold predictions ONLY; ground truth is read from
# the label dir here, so both arms are scored by the same code path.
BASE = {"merged4s_cv4": "opt3_member_seed0.pkl",
        "merged4s_s101_cv4": "opt3_member_seed101.pkl",
        "merged4s_s202_cv4": "opt3_member_seed202.pkl"}


def temporal_iou(a, b):
    i1, i2 = max(a[0], b[0]), min(a[2], b[2])
    inter = max(0.0, i2 - i1)
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) + (b[2] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def load_gt(stub, lbl_dir):
    p = os.path.join(lbl_dir, stub + ".txt")
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as fh:
        for line in fh:
            t = line.split()
            if len(t) != 5:
                continue
            xc, yc, w, h = [float(x) for x in t[1:]]
            out.append((int(t[0]), (xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2)))
    return out


def infer(exp, cache):
    if os.path.exists(cache):
        print("  using cache %s" % cache, flush=True)
        with open(cache, "rb") as fh:
            got = pickle.load(fh)
        if isinstance(got, tuple):
            return got
        # preds-only cache (opt3 format): rebuild gts from the label dir
        lbl_dir = os.path.join(DSET_FULL, "labels", "test")
        gts = {stub: load_gt(stub, lbl_dir) for stub in got}
        return got, gts
    from ultralytics import YOLO
    w = os.path.join(RUNS, "train_yolov8s_%s" % exp, "weights", "best.pt")
    if not os.path.exists(w):
        print("  ! no weights: %s" % w)
        return None
    img_dir = os.path.join(DSET_FULL, "images", "test")
    lbl_dir = os.path.join(DSET_FULL, "labels", "test")
    paths = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    print("  %s: %d test images" % (exp, len(paths)), flush=True)
    model = YOLO(w)
    preds, gts = {}, {}
    for i in range(0, len(paths), BATCH):
        chunk = paths[i:i + BATCH]
        res = model.predict(source=chunk, save=False, conf=INFER_CONF,
                            iou=IOU_NMS, max_det=MAX_DET, verbose=False, device=0)
        for pth, r in zip(chunk, res):
            stub = os.path.basename(pth)[:-4]
            preds[stub] = [(int(b.cls[0]), float(b.conf[0]),
                            tuple(float(v) for v in b.xyxyn[0])) for b in r.boxes]
            gts[stub] = load_gt(stub, lbl_dir)
        if (i // BATCH) % 100 == 0:
            print("     %6d/%d" % (i, len(paths)), flush=True)
    with open(cache, "wb") as fh:
        pickle.dump((preds, gts), fh)
    return preds, gts


def score(preds, gts, conf, iou_thr, keep=None, class_aware=False):
    tp = n_pred = n_gt = 0
    wtp = wfp = wfn = wtn = 0
    for stub, gl in gts.items():
        if keep is not None and stub not in keep:
            continue
        pl = [p for p in preds.get(stub, []) if p[1] >= conf]
        n_pred += len(pl)
        n_gt += len(gl)
        used = [False] * len(pl)
        for gc, gb in gl:
            best_j, best_v = -1, 0.0
            for j, (pc, _s, pb) in enumerate(pl):
                if used[j] or (class_aware and pc != gc):
                    continue
                v = temporal_iou(pb, gb)
                if v >= iou_thr and v > best_v:
                    best_v, best_j = v, j
            if best_j >= 0:
                used[best_j] = True
                tp += 1
        # window-level screening
        if gl and pl:
            wtp += 1
        elif gl and not pl:
            wfn += 1
        elif not gl and pl:
            wfp += 1
        else:
            wtn += 1
    P = tp / n_pred if n_pred else 0.0
    R = tp / n_gt if n_gt else 0.0
    F = 2 * P * R / (P + R) if P + R else 0.0
    sens = wtp / (wtp + wfn) if wtp + wfn else 0.0
    spec = wtn / (wtn + wfp) if wtn + wfp else 0.0
    prec = wtp / (wtp + wfp) if wtp + wfp else 0.0
    wf = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    return {"P": P, "R": R, "F1": F, "tp": tp, "n_pred": n_pred, "n_gt": n_gt,
            "win_sens": sens, "win_spec": spec, "win_prec": prec, "win_F1": wf}


def sweep(preds, gts, iou_thr, keep=None):
    best_d, best_w = None, None
    rows = []
    for c in THRESHOLDS:
        a = score(preds, gts, c, iou_thr, keep, class_aware=False)
        k = score(preds, gts, c, iou_thr, keep, class_aware=True)
        row = {"conf": c, "agnostic": a, "aware": k}
        rows.append(row)
        if best_d is None or a["F1"] > best_d["agnostic"]["F1"]:
            best_d = row
        if best_w is None or a["win_F1"] > best_w["agnostic"]["win_F1"]:
            best_w = row
    return rows, best_d, best_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--exps", nargs="*", default=None)
    args = ap.parse_args()

    man = json.load(open(MANIFEST))
    annotated = {r["rec_id"] for r in man["recordings"] if r["csv"]}

    lbl_dir = os.path.join(DSET_FULL, "labels", "test")
    all_stubs = [os.path.basename(p)[:-4]
                 for p in glob.glob(os.path.join(DSET_FULL, "images", "test", "*.jpg"))]
    keep_ann = {s for s in all_stubs if s[:s.rfind("_")] in annotated}
    print("test windows: %d total, %d from annotated recordings (%.1f%%)"
          % (len(all_stubs), len(keep_ann), 100 * len(keep_ann) / len(all_stubs)))

    todo = args.exps if args.exps else (ARMS + list(BASE))
    out = {"config": {"iou": args.iou, "infer_conf": INFER_CONF,
                      "nms_iou": IOU_NMS, "max_det": MAX_DET,
                      "test_windows_total": len(all_stubs),
                      "test_windows_annotated": len(keep_ann)},
           "arms": {}}

    for exp in todo:
        print("\n=== %s ===" % exp, flush=True)
        cache = BASE.get(exp) or "eval_noneg_cache_%s.pkl" % exp
        got = infer(exp, cache)
        if got is None:
            continue
        preds, gts = got
        res = {}
        for view, keep in (("full", None), ("annotated", keep_ann)):
            rows, bd, bw = sweep(preds, gts, args.iou, keep)
            res[view] = {"rows": rows,
                         "best_detection": {"conf": bd["conf"], **bd["agnostic"]},
                         "best_window": {"conf": bw["conf"], **bw["agnostic"]},
                         "at_015": next(r["agnostic"] for r in rows if r["conf"] == 0.15),
                         "at_015_aware": next(r["aware"] for r in rows if r["conf"] == 0.15)}
        out["arms"][exp] = res
        for view in ("full", "annotated"):
            b = res[view]["best_detection"]
            print("  %-10s best detection F1 %.4f @ conf %.2f  (P %.3f R %.3f)"
                  % (view, b["F1"], b["conf"], b["P"], b["R"]), flush=True)
        json.dump(out, open("eval_noneg_results.json", "w"), indent=1)

    # ---- summary table
    L = []
    p = L.append
    p("=" * 78)
    p("NEGATIVE-SET ABLATION - detection F1, temporal IoU >=%.2f" % args.iou)
    p("=" * 78)
    for view in ("full", "annotated"):
        p("")
        p("%s TEST VIEW%s" % (view.upper(),
          " (46,299 windows - biased against the ablation, see docstring)"
          if view == "full" else " (annotated recordings only - read this one)"))
        p("-" * 78)
        p("%-28s %10s %8s %8s %8s %9s" % ("arm", "det F1", "conf", "P", "R", "win F1"))
        for grp, label in ((list(BASE), "baseline"), (ARMS, "no-negatives")):
            vals = []
            for exp in grp:
                if exp not in out["arms"]:
                    continue
                b = out["arms"][exp][view]["best_detection"]
                w = out["arms"][exp][view]["best_window"]
                vals.append(b["F1"])
                p("%-28s %10.4f %8.2f %8.3f %8.3f %9.4f"
                  % (exp, b["F1"], b["conf"], b["P"], b["R"], w["win_F1"]))
            if len(vals) > 1:
                m = sum(vals) / len(vals)
                sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
                p("%-28s %10.4f  (sd %.4f, n=%d)" % ("  " + label + " mean", m, sd, len(vals)))
        p("")
    txt = "\n".join(L)
    print("\n" + txt)
    open("eval_noneg.log", "w").write(txt + "\n")
    json.dump(out, open("eval_noneg_results.json", "w"), indent=1)
    print("\nwrote eval_noneg_results.json and eval_noneg.log")


if __name__ == "__main__":
    main()
