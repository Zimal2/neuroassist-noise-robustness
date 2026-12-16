"""
BUILD ONE FOLD'S YOLO DATASET FROM THE MERGED CORPUS
====================================================
Replaces datasetPrep.py for the merged data. Same split semantics:

    test  = fold k
    val   = fold k+1 (mod 5)
    train = everything else

    * the unit of assignment is the RECORDING, so no window and no augmented
      copy of a window can cross the train/test boundary
    * augmented copies are TRAIN-ONLY. A copy in val/test would be a near
      duplicate of a train image and would reintroduce the leakage the whole
      split exists to remove
    * images are symlinked (they are shared by all five folds); labels are real
      copies because they are tiny

Usage:  python3 prep_merged_fold.py --fold 0
        python3 prep_merged_fold.py --fold 0 --clean     # drop clipped recordings
"""

import os
import json
import shutil
import argparse
import collections

IMAGES = "eeg_images_merged"
N_FOLDS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--no-aug", action="store_true",
                    help="control run: train on originals only")
    ap.add_argument("--clean", action="store_true",
                    help="use the clipped-recording-filtered indices")
    ap.add_argument("--seven", action="store_true", help="7-class labels")
    ap.add_argument("--four-sec", action="store_true", dest="four_sec",
                    help="4-second 3-class corpus")
    ap.add_argument("--four-sec-5c", action="store_true", dest="four_sec_5c",
                    help="ablation A2: 4-second corpus relabelled with the 5 "
                         "fine classes. Shares the 3-class images AND the "
                         "3-class fold assignment, so class grouping is the "
                         "only variable.")
    ap.add_argument("--two-sec-win", action="store_true", dest="two_sec_win",
                    help="2 s corpus (reuses the 4 s per-recording fold split)")
    ap.add_argument("--v3", action="store_true",
                    help="v3 render: A1/A2 dropped only (per-channel scaling "
                         "kept). De-confounds --v2.")
    ap.add_argument("--v2", action="store_true",
                    help="v2 render of the 4 s corpus (joint amplitude scaling, "
                         "A1/A2 dropped). Reuses the 3-class FOLD ASSIGNMENT so "
                         "the render is the only variable vs merged4s_cv*.")
    ap.add_argument("--bipolar", action="store_true",
                    help="bipolar (double banana) render of the 4 s corpus. "
                         "Same windows, same fold assignment, same labels in "
                         "class/time - only the montage (and so box height) "
                         "differs vs merged4s_cv*.")
    args = ap.parse_args()
    if getattr(args, "bipolar", False):
        args.four_sec = True
    if getattr(args, "two_sec_win", False):
        args.four_sec = True
    if getattr(args, "v3", False):
        args.four_sec = True
    if args.v2:
        args.four_sec = True
    if args.four_sec_5c:
        args.four_sec = False
    if not 0 <= args.fold < N_FOLDS:
        raise SystemExit("--fold must be 0..%d" % (N_FOLDS - 1))
    if args.seven and args.four_sec:
        raise SystemExit("--seven and --four-sec are different corpora")

    tag7 = "7" if args.seven else ("4s" if args.four_sec
                                   else ("4s_5c" if args.four_sec_5c else ""))
    four = args.four_sec or args.four_sec_5c
    tagc = "_clean" if args.clean else ""
    ANN = "eeg_data/merged_annotations%s%s.json" % (tag7, tagc)
    # The augmentation index is keyed on 10 s stubs, so it cannot apply to the
    # 4 s corpus - that build has no augmented copies yet.
    AUG = "" if four else "eeg_data/merged_aug_index%s.json" % tagc
    # A2 deliberately reuses the 3-class fold assignment: re-striping would
    # change the split as well as the class scheme and neither effect could
    # then be read off alone.
    FOLDS = ("eeg_data/merged_folds4s%s.json" % tagc if args.four_sec_5c
             else "eeg_data/merged_folds%s%s.json" % (tag7, tagc))
    LABELS = "yolo_labels_merged%s" % tag7
    images = "eeg_images_merged4s" if four else IMAGES
    if args.two_sec_win:
        # folds are per RECORDING, so the 4 s split file applies unchanged -
        # which is what keeps window length the only variable
        ANN = "eeg_data/merged_annotations2s_clean.json"
        LABELS = "yolo_labels_merged2s"
        images = "eeg_images_merged2s"
    if args.v3:
        ANN = "eeg_data/merged_annotations4s_v3_clean.json"
        LABELS = "yolo_labels_merged4s_v3"
        images = "eeg_images_merged4s_v3"
    if args.v2:
        # same windows, same fold assignment, same labels-on-disk layout - only
        # the pixels differ. merged_annotations4s_v2_clean.json was built by
        # applying v1's own 271-recording exclusion list, and its stub set is
        # identical to v1's, so corpus composition is held fixed.
        ANN = "eeg_data/merged_annotations4s_v2_clean.json"
        LABELS = "yolo_labels_merged4s_v2"
        images = "eeg_images_merged4s_v2"
    if args.bipolar:
        # built like v2: v1's own 271-recording exclusion list applied, stub
        # set verified identical to v1's, so corpus composition is fixed
        ANN = "eeg_data/merged_annotations4s_bipolar_clean.json"
        LABELS = "yolo_labels_merged4s_bipolar"
        images = "eeg_images_merged4s_bipolar"
    for p in (ANN, FOLDS):
        if not os.path.exists(p):
            raise SystemExit("%s not found - run filter_clipped_recordings.py "
                             "then build_merged_folds.py first" % p)

    root = "yolo_dataset_merged%s%s%s_fold%d%s" % (
        tag7, "_bipolar" if args.bipolar else ("_v2" if args.v2 else ("_v3" if args.v3 else ("_2s" if args.two_sec_win else ""))), tagc, args.fold,
        "_noaug" if args.no_aug else "")
    print("annotations: %s\nfolds      : %s\nlabels     : %s\n"
          % (ANN, FOLDS, LABELS))

    with open(ANN) as fh:
        A = json.load(fh)
    with open(FOLDS) as fh:
        fold_of = json.load(fh)
    aug = []
    if not args.no_aug and AUG and os.path.exists(AUG):
        with open(AUG) as fh:
            aug = json.load(fh)["aug"]

    class_map = A["class_map"]
    names = [c for c, _ in sorted(class_map.items(), key=lambda x: x[1])]

    test_recs = {r for r, f in fold_of.items() if f == args.fold}
    val_recs = {r for r, f in fold_of.items() if f == (args.fold + 1) % N_FOLDS}
    train_recs = set(fold_of) - test_recs - val_recs
    assert not (train_recs & val_recs) and not (train_recs & test_recs) \
        and not (val_recs & test_recs)

    split_of = {}
    for r in train_recs:
        split_of[r] = "train"
    for r in val_recs:
        split_of[r] = "val"
    for r in test_recs:
        split_of[r] = "test"

    buckets = {"train": [], "val": [], "test": []}
    for w in A["windows"]:
        buckets[split_of[w["rec_id"]]].append(w["stub"])
    n_orig = {k: len(v) for k, v in buckets.items()}

    n_aug_held = 0
    for a in aug:
        if split_of.get(a["rec_id"]) == "train":
            buckets["train"].append(a["stub"])
        else:
            n_aug_held += 1

    # ---- materialise ------------------------------------------------------
    if os.path.exists(root):
        shutil.rmtree(root)
    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(root, "images", s), exist_ok=True)
        os.makedirs(os.path.join(root, "labels", s), exist_ok=True)

    src_img = os.path.abspath(images)
    src_lab = os.path.abspath(LABELS)
    missing = 0
    for s, stubs in buckets.items():
        for stub in stubs:
            ip = os.path.join(src_img, stub + ".jpg")
            lp = os.path.join(src_lab, stub + ".txt")
            if not os.path.exists(ip) or not os.path.exists(lp):
                missing += 1
                continue
            os.symlink(ip, os.path.join(root, "images", s, stub + ".jpg"))
            shutil.copyfile(lp, os.path.join(root, "labels", s, stub + ".txt"))

    with open(os.path.join(root, "data.yaml"), "w") as fh:
        fh.write("path: %s\n" % os.path.abspath(root))
        fh.write("train: images/train\nval: images/val\ntest: images/test\n")
        fh.write("nc: %d\nnames:\n" % len(names))
        for i, n in enumerate(names):
            fh.write("  %d: %s\n" % (i, n))

    # ---- report + verification -------------------------------------------
    print("=" * 78)
    print("FOLD %d  ->  %s" % (args.fold, root))
    print("=" * 78)
    print("  recordings   train=%d  val=%d  test=%d"
          % (len(train_recs), len(val_recs), len(test_recs)))
    print("  originals    train=%d  val=%d  test=%d"
          % (n_orig["train"], n_orig["val"], n_orig["test"]))
    print("  aug copies   train=%d  (held out of val/test: %d)"
          % (len(buckets["train"]) - n_orig["train"], n_aug_held))
    print("  images       train=%d  val=%d  test=%d"
          % tuple(len(buckets[s]) for s in ("train", "val", "test")))
    if missing:
        print("  MISSING image/label pairs skipped: %d" % missing)

    box = {s: collections.Counter() for s in buckets}
    for s in buckets:
        d = os.path.join(root, "labels", s)
        for f in os.listdir(d):
            for line in open(os.path.join(d, f)):
                if line.strip():
                    box[s][names[int(line.split()[0])]] += 1
    print("\n  %-24s %10s %10s %10s" % ("class", "train", "val", "test"))
    for n in names:
        print("  %-24s %10d %10d %10d" % (n, box["train"][n], box["val"][n], box["test"][n]))
    print("  %-24s %10d %10d %10d"
          % ("TOTAL", sum(box["train"].values()), sum(box["val"].values()),
             sum(box["test"].values())))

    # leakage check: a recording must appear in exactly one split
    seen = collections.defaultdict(set)
    for s in buckets:
        d = os.path.join(root, "images", s)
        for f in os.listdir(d):
            stub = f[:-4]
            rec = stub.split("_w")[0]
            seen[rec].add(s)
    bad = {r: v for r, v in seen.items() if len(v) > 1}
    print("\n  recordings appearing in >1 split: %d  %s"
          % (len(bad), "LEAK" if bad else "OK"))
    if bad:
        for r, v in list(bad.items())[:5]:
            print("     %s -> %s" % (r, v))
    aug_in_eval = [f for s in ("val", "test")
                   for f in os.listdir(os.path.join(root, "images", s)) if "_ca" in f]
    print("  augmented copies in val/test: %d  %s"
          % (len(aug_in_eval), "LEAK" if aug_in_eval else "OK"))


if __name__ == "__main__":
    main()
