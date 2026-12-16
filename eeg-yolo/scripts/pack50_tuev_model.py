"""
MERGED MODEL (hneg + TUEV) ON THE 50-CLIP NEUROLOGIST PACK        (2026-12-12)
Copy of pack50_best_model.py (untouched) for merged4s_tuev.
==============================================================================
The pack's analyst key holds BASELINE (merged4s_cv<k>) predictions. This adds the
best model, merged4s_tuev_cv<k> (k = the recording's test fold, so it never
trained on it), on the same 26 recordings, using the same rendered grid windows
(build_neuro_pack render cache), same inference (conf 0.02, NMS 0.6, max_det 300)
and the same CSV layout:
  neuro_pack_50_analyst/MODEL_PREDICTIONS_clips_BEST_tuev.csv   (clip seconds 0-10)
  neuro_pack_50_analyst/MODEL_PREDICTIONS_full_BEST_tuev.csv    (recording seconds)
Sanity: per-window max conf must match the hneg cached test predictions.
"""
import csv, os, pickle, statistics
from ultralytics import YOLO
import build_neuro_pack as N

KEY = "neuro_pack_50_analyst"
WIN, PAGE = 4, 10
kc = list(csv.DictReader(open(KEY + "/KEY_clips.csv")))
fold = {r["rec_id"]: int(r["test_fold"]) for r in kc}
case = {r["rec_id"]: r["case"] for r in kc}
P = {}
for k in sorted(set(fold.values())):
    m = YOLO(os.path.join(N.RUNS, "train_yolov8s_merged4s_tuev_cv%d" % k, "weights", "best.pt"))
    for rid in sorted(r for r in fold if fold[r] == k):
        d = os.path.join(N.SCR, rid)
        fs = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
        res = {}
        for i in range(0, len(fs), 32):
            for f, r in zip(fs[i:i + 32], m.predict([os.path.join(d, x) for x in fs[i:i + 32]], conf=0.02, iou=0.6,
                                                     max_det=300, verbose=False, device=0)):
                w = int(f[1:5]); t0 = w * WIN
                res[w] = [(int(c), float(s), t0 + WIN * (xc - bw / 2), t0 + WIN * (xc + bw / 2), N.chans_of_box(yc, bh))
                          for (xc, yc, bw, bh), c, s in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        P[rid] = res
        print("  %s fold %d: %d windows" % (rid, k, len(fs)), flush=True)
pickle.dump(P, open(os.path.join(N.SCR, "preds_tuev_pack50.pkl"), "wb"))

chk = []
for rid, k in fold.items():
    c = pickle.load(open("eval_foldcache_rebuild_merged4s_tuev_cv%d.pkl" % k, "rb"))
    c = c[0] if isinstance(c, tuple) else c
    for w, bx in P[rid].items():
        x = c.get("%s_w%04d" % (rid, w))
        if x is not None:
            chk.append(abs(max([b[1] for b in bx], default=0) - max([b[1] for b in x], default=0)))
print("check vs cached tuev test predictions: %d windows, median |dconf| %.4f" % (len(chk), statistics.median(chk) if chk else -1))
assert chk and statistics.median(chk) < 0.01

def wcsv(p, rows):
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

mc = []
for r in kc:
    rid, p0 = r["rec_id"], int(float(r["clip_start_in_recording_s"]))
    dets = [x for w in range(p0 // WIN, (p0 + PAGE) // WIN + 1) for x in P[rid].get(w, []) if x[2] < p0 + PAGE and x[3] > p0]
    for x in sorted(dets, key=lambda x: x[2]):
        if x[1] >= 0.05:
            mc.append({"window_id": r["window_id"], "class": N.CLASSES[x[0]], "conf": round(x[1], 3),
                       "start_s_in_clip": round(max(x[2] - p0, 0), 2), "end_s_in_clip": round(min(x[3] - p0, PAGE), 2),
                       "channels": " ".join(x[4]), "clip": r["clip"]})
mf = [{"case": case[rid], "rec_id": rid, "class": N.CLASSES[x[0]], "conf": round(x[1], 3), "start_s": round(x[2], 2),
       "end_s": round(x[3], 2), "channels": " ".join(x[4])}
      for rid in sorted(P, key=lambda r: case[r]) for x in sorted((x for w in P[rid].values() for x in w), key=lambda x: x[2]) if x[1] >= 0.05]
wcsv(KEY + "/MODEL_PREDICTIONS_clips_BEST_tuev.csv", mc)
wcsv(KEY + "/MODEL_PREDICTIONS_full_BEST_tuev.csv", mf)
print("clip rows %d, full rows %d" % (len(mc), len(mf)))
