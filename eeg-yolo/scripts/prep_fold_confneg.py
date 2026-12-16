"""
CONFIDENT-NEGATIVE FOLD DATASETS (idea #2, Beniczky 2026)           (2026-12-08)
==============================================================================
Problem: unlabelled windows inside ABNORMAL (annotated) recordings are trained as
"no event", but the neurologist found events in 6/6 such stretches checked - the
original labels are incomplete, so we teach the model to ignore real events.

confneg fold k = EXACTLY the hneg fold-k train set (annotated recordings + round-1
hard negatives) MINUS the uncertain windows: empty-label windows of annotated
recordings where a detector that NEVER trained on that recording fires >= 0.25
(the hneg model of the recording's own test fold, merged4s_hneg_cv<j>, cached
predictions). Normal-recording windows and hard negatives are untouched.
val / test = the baseline fold's (identical to every other arm).
Caveat: for a fold-k train recording in fold j, hneg_cv<j> was trained on data
that includes fold k's test recordings; it only decides which TRAIN windows to
drop, so leakage is indirect (noted in STATUS).
Separate experiment: new dirs only (images/labels are symlinks), nothing existing
is modified. Writes confneg_dropped_fold<k>.json.

Usage: python3 prep_fold_confneg.py --fold 4 [--thr 0.25]
"""
import argparse, json, os, pickle

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--thr", type=float, default=0.25)
    a = ap.parse_args(); k = a.fold
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    fold_of = json.load(open("eeg_data/merged_folds4s_clean.json"))
    rid = lambda s: s[:s.rfind("_")]
    src = {"train": "yolo_dataset_merged4s_hneg_clean_fold%d" % k,
           "val": "yolo_dataset_merged4s_clean_fold%d" % k, "test": "yolo_dataset_merged4s_clean_fold%d" % k}
    dst = "yolo_dataset_merged4s_confneg_clean_fold%d" % k
    caches, dropped = {}, []
    for split, sd in src.items():
        di, dl = os.path.join(dst, "images", split), os.path.join(dst, "labels", split)
        os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
        n = 0
        for name in sorted(os.listdir(os.path.join(sd, "images", split))):
            stub = name[:-4]
            ls = os.path.join(sd, "labels", split, stub + ".txt")
            if split == "train" and man[rid(stub)]["csv"] and os.path.getsize(ls) == 0:
                j = fold_of[rid(stub)]
                assert j != k, stub
                if j not in caches:
                    c = pickle.load(open("eval_foldcache_rebuild_merged4s_hneg_cv%d.pkl" % j, "rb"))
                    caches[j] = c[0] if isinstance(c, tuple) else c
                p = caches[j].get(stub)
                if p is None:
                    raise SystemExit("no out-of-fold prediction for %s" % stub)
                mx = max([b[1] for b in p], default=0.0)
                if mx >= a.thr:
                    dropped.append([stub, round(mx, 3)]); continue
            d = os.path.join(di, name)
            if not os.path.lexists(d):
                os.symlink(os.path.realpath(os.path.join(sd, "images", split, name)), d)
            ld = os.path.join(dl, stub + ".txt")
            if not os.path.lexists(ld):
                os.symlink(os.path.realpath(ls), ld)
            n += 1
        print("fold %d %-5s %d images" % (k, split, n))
    print("fold %d dropped %d uncertain windows (thr %.2f)" % (k, len(dropped), a.thr))
    json.dump({"thr": a.thr, "dropped": dropped}, open("confneg_dropped_fold%d.json" % k, "w"))
    yml = open(os.path.join(src["val"], "data.yaml")).read().replace(os.path.abspath(src["val"]), os.path.abspath(dst))
    open(os.path.join(dst, "data.yaml"), "w").write(yml)

if __name__ == "__main__":
    main()
