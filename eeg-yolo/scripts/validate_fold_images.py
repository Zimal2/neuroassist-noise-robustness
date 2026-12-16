"""
REPORT IMAGES THAT WILL NOT DECODE RIGHT NOW            (pre-flight, 2026-10-01)
==============================================================================
REPORT ONLY - this script never moves, deletes or lists a file as permanently
bad. That restraint is the whole point, and it was learned the hard way.

On 2026-10-01 an evaluation aborted on mh_2021_0000634_w0033.jpg: PIL raised
"broken data stream", djpeg reported "bad Huffman code / unsupported marker
0x8c", and a lenient decode left the bottom 112 of 640 rows blank. It looked
exactly like a file corrupted when it was written.

Three hours later the SAME file, same size, same mtime, same md5, decoded
cleanly five times out of five, with zero blank rows and no djpeg warning.
The bytes on disk were always correct. The corruption was in the PAGE CACHE -
this machine's RAM fault (SS 6.2h) served bad bytes to every reader until the
cached page was evicted and re-read from disk.

So on this machine a failed decode is a symptom of the hardware, not evidence
about the file. Quarantining would have deleted healthy training data, and
adding it to a corrupt list would have permanently excluded a good image.

What to do instead, and what the pipeline now does:
  * RETRY. run_hardened.sh resumes on crash; eval_noneg_folds.py retries a
    failed batch image by image. Both normally succeed on the retry.
  * Treat a repeat failure as "the machine is unwell", not "the data is bad".
  * The real fix is hardware: replace the RAM (mixed CL14/CL16, ECC off,
    memtest86+ errors confirmed 2026-09-10).

Usage:  python3 validate_fold_images.py <dataset_dir> [--splits train val]
        python3 validate_fold_images.py --all-folds         # every noneg fold
Exits 0 unless the dataset itself is missing.
"""
import argparse
import glob
import json
import os
import sys
import warnings


def check_one(path, attempts=3):
    """Return None if readable, else a short reason.

    Retries, because on this machine a failed decode usually means the PAGE
    CACHE is serving corrupted bytes, not that the file is bad - see the
    2026-10-01 entry in PROJECT_NOTES SS 6.2h. A re-read after the cache is
    evicted succeeds on the identical file.
    """
    why = None
    for _ in range(attempts):
        why = _check_once(path)
        if why is None:
            return None
    return why


def _check_once(path):
    try:
        from PIL import Image
        with warnings.catch_warnings():
            warnings.simplefilter("error")          # "premature end" -> raise
            im = Image.open(path)
            im.load()
            im.convert("RGB")
    except Exception as e:
        return "PIL:%s" % type(e).__name__
    try:
        import cv2
        a = cv2.imread(path)                        # the decoder training uses
        if a is None or a.size == 0:
            return "cv2:returned-None"
    except Exception as e:
        return "cv2:%s" % type(e).__name__
    return None


def validate(dataset, splits):
    """REPORT ONLY. Nothing is moved or deleted.

    An earlier version quarantined failures. That was wrong: the file it was
    written for (mh_2021_0000634_w0033.jpg) decoded clean 5/5 times a few hours
    later, same bytes, same mtime - the corruption was in RAM, not on disk.
    Deleting training data because of a memory fault would be a real loss for
    an imaginary problem.
    """
    if not os.path.isdir(dataset):
        print("missing dataset: %s" % dataset)
        return None
    report = {"dataset": dataset, "checked": 0, "unreadable": [], "splits": {}}

    for split in splits:
        idir = os.path.join(dataset, "images", split)
        if not os.path.isdir(idir):
            continue
        files = sorted(glob.glob(os.path.join(idir, "*.jpg")))
        bad = []
        for p in files:
            why = check_one(p)
            if why:
                bad.append((p, why))
        report["checked"] += len(files)
        report["splits"][split] = {"n": len(files), "bad": len(bad)}

        for p, why in bad:
            stub = os.path.basename(p)[:-4]
            report["unreadable"].append({"stub": stub, "split": split,
                                         "why": why,
                                         "corpus_file": os.path.realpath(p)})
            print("  UNREADABLE (not removed) %-30s %s  [%s]" % (stub, why, split),
                  flush=True)

    # a .cache file remembers the old file list and would resurrect them
    for c in glob.glob(os.path.join(dataset, "labels", "*.cache")):
        os.remove(c)
        print("  cleared stale scan cache: %s" % os.path.basename(c), flush=True)

    n = len(report["unreadable"])
    print("%s: checked %d images, %d unreadable right now"
          % (os.path.basename(dataset), report["checked"], n), flush=True)
    if n:
        print("  NOTE: nothing was removed. On this machine an unreadable image"
              " is usually a RAM-corrupted page cache entry, not a bad file."
              " run_hardened.sh will retry and normally succeeds.", flush=True)

    with open(os.path.join(dataset, "validate_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("--splits", nargs="*", default=["train", "val"])
    ap.add_argument("--all-folds", action="store_true")
    a = ap.parse_args()
    if a.all_folds:
        for f in range(5):
            validate("yolo_dataset_merged4s_noneg_clean_fold%d" % f, a.splits)
    elif a.dataset:
        if validate(a.dataset, a.splits) is None:
            sys.exit(1)
    else:
        ap.error("give a dataset dir or --all-folds")


if __name__ == "__main__":
    main()
