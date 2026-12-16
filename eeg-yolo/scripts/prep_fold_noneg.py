"""
FOLD DATASET WITH THE NEVER-READ RECORDINGS REMOVED FROM TRAIN   (step 3)
=========================================================================
Tests the hypothesis from miss_anatomy.py / verify_negative_set.py: that
windows from recordings nobody ever read for events are supplying false
background gradients and suppressing detections.

Exposure being removed (verify_negative_set_results.json):
  * 4,267 of 5,456 recordings have no CSV at all. build_merged_dataset.py
    gives them _events=[] and keep_normal() samples 10% of their windows.
  * They are 47.9% of the whole corpus and 82.9% of every background window.
  * Of 24 old-campaign 'normal' recordings that NMT-4K later read, 21 (88%)
    carried kept-class events.

DESIGN - one variable only.
  train : windows from annotated recordings only. Never-read recordings gone.
  val   : IDENTICAL to the baseline fold. Not filtered.
  test  : IDENTICAL to the baseline fold. Not filtered.

Leaving val unfiltered is deliberate and CONSERVATIVE. The new arm will fire
on unchecked-negative val windows that the baseline learned to stay silent on,
which costs it val precision and can only make its early-stopped checkpoint
WORSE. A positive result survives that bias; a negative one is confounded by
it and must not be read as refuting the hypothesis.

Test stays identical so the numbers are directly comparable to the existing
fold-4 three-seed baseline (detection F1 0.616 / 0.599 / 0.598, sd 0.0101).
eval_noneg.py additionally scores the annotated-only test subset, because
false positives on never-read test windows cannot be adjudicated either.

Images are symlinked (as prep_merged_fold.py does); labels are copied.
Writes a NEW directory; touches nothing that exists.

Usage:  python3 prep_fold_noneg.py --fold 4
"""

import argparse
import collections
import json
import os
import shutil

SRC = "yolo_dataset_merged4s_clean_fold%d"
DST = "yolo_dataset_merged4s_noneg_clean_fold%d"
MANIFEST = "eeg_data/merged_manifest.json"


def rec_id_of(stub):
    """'ffh_2025_0000400_1_w0007' -> 'ffh_2025_0000400_1'. Tags are w#### / e####."""
    i = stub.rfind("_")
    return stub[:i] if i > 0 else stub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src, dst = SRC % args.fold, DST % args.fold
    if not os.path.isdir(src):
        raise SystemExit("missing source dataset: %s" % src)

    man = json.load(open(MANIFEST))
    annotated = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    print("annotated recordings in manifest: %d" % len(annotated))

    report = {"fold": args.fold, "source": src, "dest": dst, "splits": {}}

    for split in ("train", "val", "test"):
        si = os.path.join(src, "images", split)
        sl = os.path.join(src, "labels", split)
        names = sorted(os.listdir(si))
        filt = (split == "train")

        keep, drop = [], []
        for n in names:
            stub = n[:-4]
            (keep if (not filt or rec_id_of(stub) in annotated) else drop).append(n)

        # how many dropped images actually carried a box - should be ZERO,
        # because never-read recordings have no events by construction. A
        # non-zero count means rec_id parsing is wrong and must stop the build.
        dropped_with_labels = 0
        for n in drop:
            lp = os.path.join(sl, n[:-4] + ".txt")
            if os.path.exists(lp) and os.path.getsize(lp) > 0:
                dropped_with_labels += 1

        rk = len({rec_id_of(n[:-4]) for n in keep})
        rd = len({rec_id_of(n[:-4]) for n in drop})
        print("%-6s kept %7d / %7d images  (%6d dropped, %4d recordings)%s"
              % (split, len(keep), len(names), len(drop), rd,
                 "  [UNFILTERED]" if not filt else ""))
        if dropped_with_labels:
            raise SystemExit(
                "ABORT: %d dropped images carry a non-empty label file. "
                "rec_id parsing is wrong - never-read recordings cannot have "
                "boxes." % dropped_with_labels)

        report["splits"][split] = {
            "filtered": filt, "kept": len(keep), "total": len(names),
            "dropped": len(drop), "recordings_kept": rk, "recordings_dropped": rd,
        }

        if args.dry_run:
            continue

        di = os.path.join(dst, "images", split)
        dl = os.path.join(dst, "labels", split)
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        for n in keep:
            s_img = os.path.join(si, n)
            d_img = os.path.join(di, n)
            if not os.path.lexists(d_img):
                # resolve through the source symlink to the real image
                os.symlink(os.path.realpath(s_img), d_img)
            s_lbl = os.path.join(sl, n[:-4] + ".txt")
            d_lbl = os.path.join(dl, n[:-4] + ".txt")
            if os.path.exists(s_lbl) and not os.path.exists(d_lbl):
                shutil.copyfile(s_lbl, d_lbl)

    if not args.dry_run:
        yml = open(os.path.join(src, "data.yaml")).read()
        yml = yml.replace(os.path.abspath(src), os.path.abspath(dst))
        open(os.path.join(dst, "data.yaml"), "w").write(yml)
        json.dump(report, open("prep_fold_noneg_report.json", "w"), indent=1)
        print("\nwrote %s and prep_fold_noneg_report.json" % dst)
    else:
        print("\n(dry run - nothing written)")


if __name__ == "__main__":
    main()
