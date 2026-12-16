"""
HNEG + TUEV (60 Hz NOTCH) FOLD DATASETS                          (2026-12-09)
==============================================================================
yolo_dataset_merged4s_tuevnotch_clean_fold{k}:
  train = EXACTLY the hneg fold-k train set + every TUEV *train-subset* window
          (tuev_ext_notch = 60/120 Hz notch render; SPSW+GPED -> Epileptiform boxes; BCKG/ARTF/
          EYEM windows as negatives; windows holding PLED left out), each TUEV
          window linked REPEAT=3 times (TUEV is ~2k windows vs ~80k NMT).
  val / test = the baseline fold's (identical to every other arm).
TUEV *eval*-subset recordings are never used here (they are the external test).
Symlinks only, new dirs; nothing existing is modified.
Usage: python3 prep_fold_tuevnotch.py --fold 4
"""
import argparse, json, os

REPEAT = 3


def link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(os.path.realpath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    k = ap.parse_args().fold
    src = {"train": "yolo_dataset_merged4s_hneg_clean_fold%d" % k,
           "val": "yolo_dataset_merged4s_clean_fold%d" % k, "test": "yolo_dataset_merged4s_clean_fold%d" % k}
    dst = "yolo_dataset_merged4s_tuevnotch_clean_fold%d" % k
    for split, sd in src.items():
        di, dl = os.path.join(dst, "images", split), os.path.join(dst, "labels", split)
        os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
        n = 0
        for name in os.listdir(os.path.join(sd, "images", split)):
            link(os.path.join(sd, "images", split, name), os.path.join(di, name))
            link(os.path.join(sd, "labels", split, name[:-4] + ".txt"), os.path.join(dl, name[:-4] + ".txt"))
            n += 1
        print("fold %d %-5s %d NMT images" % (k, split, n))
    ti, tl = "tuev_ext_notch/yolo_dataset/images/test", "tuev_ext_notch/yolo_dataset/labels/test"
    W = [w for r in json.load(open("tuev_ext_notch/windows.json")) if r["split"] == "train"
         for w in r["windows"] if not w["pled"]]
    di, dl = os.path.join(dst, "images", "train"), os.path.join(dst, "labels", "train")
    for w in W:
        for r in range(REPEAT):
            stub = "%s_r%d" % (w["stub"], r)
            link(os.path.join(ti, w["stub"] + ".jpg"), os.path.join(di, stub + ".jpg"))
            link(os.path.join(tl, w["stub"] + ".txt"), os.path.join(dl, stub + ".txt"))
    print("fold %d train +%d TUEV windows x%d (%d with Epileptiform boxes)"
          % (k, len(W), REPEAT, sum(w["n_epi"] > 0 for w in W)))
    yml = open(os.path.join(src["val"], "data.yaml")).read().replace(os.path.abspath(src["val"]), os.path.abspath(dst))
    open(os.path.join(dst, "data.yaml"), "w").write(yml)


if __name__ == "__main__":
    main()
