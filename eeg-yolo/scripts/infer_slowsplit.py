"""
SLOWING SPLIT - predictions merged back to 3 groups                  (2026-12-12)
For each merged4s_slowsplit_cv{k}: run the model on the baseline fold-k NMT test
windows and on the TUEV windows, map class 3 (Slowing diffuse) -> 1 (Slowing), then
class-agnostic NMS among the merged Slowing boxes (same IoU as inference), so a
focal + diffuse box on one event counts once. Raw 4-class caches stay in
slowsplit_cache/raw_*; merged caches go where the standard evals read them:
  eval_foldcache_rebuild_merged4s_slowsplit_cv{k}.pkl   (NMT)
  slowsplit_cache/merged4s_slowsplit_cv{k}_tuev.pkl     (TUEV)
"""
import os, pickle
import eval_noneg as en
import eval_noneg_folds as ef

os.makedirs("slowsplit_cache", exist_ok=True)


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def merge(preds):
    out = {}
    for s, bs in preds.items():
        other = [b for b in bs if b[0] not in (1, 3)]
        slow = sorted([(1, sc, bx) for c, sc, bx in bs if c in (1, 3)], key=lambda b: -b[1])
        keep = []
        for b in slow:
            if all(iou(b[2], q[2]) < en.IOU_NMS for q in keep):
                keep.append(b)
        out[s] = sorted(other + keep, key=lambda b: -b[1])
    return out


for k in range(5):
    exp = "merged4s_slowsplit_cv%d" % k
    for tag, dset, final in (("nmt", "yolo_dataset_merged4s_clean_fold%d" % k, "eval_foldcache_rebuild_%s.pkl" % exp),
                             ("tuev", "tuev_ext/yolo_dataset", "slowsplit_cache/%s_tuev.pkl" % exp)):
        if os.path.exists(final):
            continue
        raw, _ = ef.infer(exp, dset, "slowsplit_cache/raw_%s_%s.pkl" % (exp, tag))
        m = merge(raw)
        pickle.dump(m, open(final, "wb"))
        nr, nm = sum(len(v) for v in raw.values()), sum(len(v) for v in m.values())
        print("%s %-4s: %d windows, %d raw boxes -> %d after merge" % (exp, tag, len(m), nr, nm), flush=True)
