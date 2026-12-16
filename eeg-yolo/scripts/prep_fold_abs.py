"""
ABSOLUTE-AMPLITUDE FOLD DATASETS                                    (2026-12-02)
==============================================================================
yolo_dataset_merged4s_abshneg_clean_fold{k}: EXACTLY the hneg fold-k dataset
(same train names = no-neg train + round-1 hard negatives; same val/test names as
the baseline fold), but every image comes from eeg_images_merged4s_abs
(build_merged_dataset.py --absamp). Labels are unchanged (same geometry), linked
from the source datasets. The only difference from hneg is the amplitude scaling.

Usage: python3 prep_fold_abs.py --fold 4
"""
import argparse
import os

IMG = "eeg_images_merged4s_abs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    k = ap.parse_args().fold
    src = {"train": "yolo_dataset_merged4s_hneg_clean_fold%d" % k,
           "val": "yolo_dataset_merged4s_clean_fold%d" % k,
           "test": "yolo_dataset_merged4s_clean_fold%d" % k}
    dst = "yolo_dataset_merged4s_abshneg_clean_fold%d" % k
    missing = 0
    for split, sd in src.items():
        di, dl = os.path.join(dst, "images", split), os.path.join(dst, "labels", split)
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        n = 0
        for name in os.listdir(os.path.join(sd, "images", split)):
            im = os.path.abspath(os.path.join(IMG, name))
            if not os.path.exists(im):
                missing += 1
                continue
            d = os.path.join(di, name)
            if not os.path.lexists(d):
                os.symlink(im, d)
            ls = os.path.realpath(os.path.join(sd, "labels", split, name[:-4] + ".txt"))
            ld = os.path.join(dl, name[:-4] + ".txt")
            if not os.path.lexists(ld):
                if os.path.exists(ls):
                    os.symlink(ls, ld)
                else:
                    open(ld, "w").close()
            n += 1
        print("fold %d %-5s %d images" % (k, split, n))
    if missing:
        raise SystemExit("fold %d: %d images missing from %s - render incomplete" % (k, missing, IMG))
    yml = open(os.path.join(src["val"], "data.yaml")).read().replace(
        os.path.abspath(src["val"]), os.path.abspath(dst))
    open(os.path.join(dst, "data.yaml"), "w").write(yml)


if __name__ == "__main__":
    main()
