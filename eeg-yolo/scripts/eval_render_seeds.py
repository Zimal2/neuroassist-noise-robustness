"""
RENDER EXPERIMENTS vs THE 3-SEED BASELINE - fold 4        (v2 seeds, bipolar)
=============================================================================
Scores a render arm (3 seeds) against the existing 3-seed referential baseline
with the SAME code path as eval_noneg.py / audit_fullview.py: inference at conf
0.02, NMS 0.6, max_det 300; class-agnostic one-to-one matching at temporal IoU
>= 0.30; formal operating point conf 0.15.

Each arm is inferred on ITS OWN test images (same 46,299 stubs as v1, different
pixels) and scored against its own label files. Class and time are identical to
v1's by construction (verified for bipolar by make_bipolar_clean.py), so the
temporal F1 is directly comparable. 2-D mAP50 is read from <exp>_results.json;
for bipolar it is only indicative, because box heights are defined differently.

Bar (PROJECT_NOTES SS 6.2j): +0.020 detection F1 on 3 seeds. No significance
test on n=3 - per-seed values, mean +- sd and the delta are the result.

Usage:  python3 eval_render_seeds.py --arm v2
        python3 eval_render_seeds.py --arm bipolar
Writes eval_render_<arm>_results.json / .log and eval_render_cache_<exp>.pkl.
"""
import argparse
import glob
import json
import os
import pickle
import statistics

import eval_noneg as en

RUNS = en.RUNS
V1 = "yolo_dataset_merged4s_clean_fold4"
ARMS = {
    "baseline": [("merged4s_cv4", V1, "opt3_member_seed0.pkl"),
                 ("merged4s_s101_cv4", V1, "opt3_member_seed101.pkl"),
                 ("merged4s_s202_cv4", V1, "opt3_member_seed202.pkl")],
    "v2": [(e, "yolo_dataset_merged4s_v2_clean_fold4", None)
           for e in ("merged4s_v2_cv4", "merged4s_v2_s101_cv4", "merged4s_v2_s202_cv4")],
    "bipolar": [(e, "yolo_dataset_merged4s_bipolar_clean_fold4", None)
                for e in ("merged4s_bip_cv4", "merged4s_bip_s101_cv4", "merged4s_bip_s202_cv4")],
    # same corpus as the baseline - only the resolution differs, so inference must
    # run at 960 too (IMGSZ below), otherwise the model is tested off-distribution
    "imgsz960": [(e, V1, None)
                 for e in ("merged4s_960_cv4", "merged4s_960_s101_cv4", "merged4s_960_s202_cv4")],
}
IMGSZ = {"imgsz960": 960}
BAR = 0.020
# Runs that predate per-run <exp>_results.json: fold-4 TEST mAP50 as printed in
# their own training logs ("all 46299 27615 ..." row).
MAP50_FROM_LOG = {"merged4s_cv4": 0.408, "merged4s_s101_cv4": 0.401,
                  "merged4s_s202_cv4": 0.384, "merged4s_v2_cv4": 0.424}


def infer(exp, dset, cache, imgsz=640):
    cache = cache or "eval_render_cache_%s.pkl" % exp
    lbl = os.path.join(dset, "labels", "test")
    img = os.path.join(dset, "images", "test")
    stubs = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(img, "*.jpg")))
    gts = {s: en.load_gt(s, lbl) for s in stubs}
    if os.path.exists(cache):
        got = pickle.load(open(cache, "rb"))
        return (got[0] if isinstance(got, tuple) else got), gts
    from ultralytics import YOLO
    w = os.path.join(RUNS, "train_yolov8s_%s" % exp, "weights", "best.pt")
    if not os.path.exists(w):
        raise SystemExit("no weights: %s" % w)
    model = YOLO(w)
    preds = {}
    paths = [os.path.join(img, s + ".jpg") for s in stubs]
    for i in range(0, len(paths), en.BATCH):
        chunk = paths[i:i + en.BATCH]
        res = model.predict(source=chunk, save=False, conf=en.INFER_CONF, iou=en.IOU_NMS,
                            imgsz=imgsz, max_det=en.MAX_DET, verbose=False, device=0)
        for p, r in zip(chunk, res):
            preds[os.path.basename(p)[:-4]] = [
                (int(b.cls[0]), float(b.conf[0]), tuple(float(v) for v in b.xyxyn[0]))
                for b in r.boxes]
    pickle.dump(preds, open(cache, "wb"))
    return preds, gts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["v2", "bipolar", "imgsz960"])
    arm = ap.parse_args().arm

    man = json.load(open(en.MANIFEST))
    annotated = {r["rec_id"] for r in man["recordings"] if r["csv"]}

    res = {}
    for grp in ("baseline", arm):
        for exp, dset, cache in ARMS[grp]:
            print("scoring %s" % exp, flush=True)
            preds, gts = infer(exp, dset, cache, IMGSZ.get(grp, 640))
            keep = {s for s in gts if s[:s.rfind("_")] in annotated}
            row = {"n_test": len(gts)}
            for view, k in (("annotated", keep), ("full", None)):
                row[view] = {c: en.score(preds, gts, c, 0.3, keep=k) for c in en.THRESHOLDS}
            rj = "%s_results.json" % exp
            row["mAP50"] = (json.load(open(rj))["test"]["mAP50"] if os.path.exists(rj)
                            else MAP50_FROM_LOG.get(exp))
            res.setdefault(grp, {})[exp] = row

    n = {g: {e: r["n_test"] for e, r in res[g].items()} for g in res}
    if len({v for d in n.values() for v in d.values()}) != 1:
        raise SystemExit("test sets differ in size: %s" % n)

    def pick(grp, view, key, c=0.15):
        return [r[view][c][key] for r in res[grp].values()]

    def ms(v):
        return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

    L = ["=" * 78, "RENDER ARM '%s' vs 3-SEED BASELINE - fold 4, conf 0.15, temporal IoU >= 0.30" % arm,
         "=" * 78, "", "%-26s %9s %9s %7s %7s %9s %8s"
         % ("run", "ann F1", "full F1", "P", "R", "win F1", "mAP50")]
    for grp in ("baseline", arm):
        for e, r in res[grp].items():
            a, f = r["annotated"][0.15], r["full"][0.15]
            L.append("%-26s %9.4f %9.4f %7.3f %7.3f %9.4f %8s"
                     % (e, a["F1"], f["F1"], a["P"], a["R"], a["win_F1"],
                        "%.4f" % r["mAP50"] if r["mAP50"] is not None else "-"))
    L.append("")
    summ = {}
    for grp in ("baseline", arm):
        summ[grp] = {"ann_F1": ms(pick(grp, "annotated", "F1")),
                     "full_F1": ms(pick(grp, "full", "F1")),
                     "ann_P": ms(pick(grp, "annotated", "P")),
                     "ann_R": ms(pick(grp, "annotated", "R")),
                     "win_F1": ms(pick(grp, "annotated", "win_F1"))}
        m = [r["mAP50"] for r in res[grp].values() if r["mAP50"] is not None]
        summ[grp]["mAP50"] = ms(m) if len(m) == 3 else None
        s = summ[grp]
        L.append("%-9s mean  ann F1 %.4f +- %.4f   full F1 %.4f +- %.4f   P %.3f  R %.3f%s"
                 % (grp, s["ann_F1"][0], s["ann_F1"][1], s["full_F1"][0], s["full_F1"][1],
                    s["ann_P"][0], s["ann_R"][0],
                    "   mAP50 %.4f +- %.4f" % s["mAP50"] if s["mAP50"] else ""))
    d_ann = summ[arm]["ann_F1"][0] - summ["baseline"]["ann_F1"][0]
    d_full = summ[arm]["full_F1"][0] - summ["baseline"]["full_F1"][0]
    L += ["", "DELTA vs baseline (3-seed means)",
          "  annotated det F1 %+.4f   (bar +%.3f: %s)" % (d_ann, BAR, "CLEARS" if d_ann >= BAR else "does not clear"),
          "  full-view det F1 %+.4f" % d_full]
    if summ[arm]["mAP50"] and summ["baseline"]["mAP50"]:
        L.append("  mAP50            %+.4f%s" % (summ[arm]["mAP50"][0] - summ["baseline"]["mAP50"][0],
                 "   (indicative only: box heights differ)" if arm == "bipolar" else ""))
    L += ["", "FIXED-THRESHOLD TABLE, annotated view (3-seed mean det F1) - descriptive only",
          "%6s %10s %10s" % ("conf", "baseline", arm)]
    for c in en.THRESHOLDS:
        L.append("%6.2f %10.4f %10.4f" % (c, statistics.mean(pick("baseline", "annotated", "F1", c)),
                                          statistics.mean(pick(arm, "annotated", "F1", c))))
    txt = "\n".join(L)
    print(txt)
    open("eval_render_%s.log" % arm, "w").write(txt + "\n")
    json.dump({"arm": arm, "per_run": res, "summary": summ, "delta_ann_F1": d_ann,
               "delta_full_F1": d_full, "bar": BAR},
              open("eval_render_%s_results.json" % arm, "w"), indent=1)


if __name__ == "__main__":
    main()
