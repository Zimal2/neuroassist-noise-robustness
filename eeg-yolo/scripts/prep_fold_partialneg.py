"""
FOLD DATASET WITH UNCHECKED RECORDINGS RETAINED AT A REDUCED RATE
=================================================================
Dose-response middle point between:
    100% retention = the baseline (merged4s_cv4)
      0% retention = the no-negatives arm (merged4s_noneg_cv4)

The 0% arm gains +0.036 annotated detection F1 but more than doubles firing on
never-read recordings (6.9 -> 15.7 per hour). If a partial dose keeps most of
the annotated gain while firing far less, it dominates both ends and is the
one to carry to five folds.

Ultralytics has no per-sample background loss weight - reducing background
gradient means patching the TAL assigner, against a codebase on a machine with
a confirmed RAM fault. Retention is the equivalent lever that needs no loss
surgery: a recording kept at 25% contributes a quarter of the false-background
gradient it did before.

Selection is by a hash of the recording id, so the retained subset is stable
across folds and reruns, and no recording is half-in.

train : annotated recordings + RETAIN of the never-read ones
val   : identical to the baseline fold, unfiltered
test  : identical to the baseline fold, unfiltered

Usage:  python3 prep_fold_partialneg.py --fold 4 --retain 0.25
"""

import argparse
import hashlib
import json
import os
import shutil

SRC = "yolo_dataset_merged4s_clean_fold%d"
MANIFEST = "eeg_data/merged_manifest.json"


def rec_id_of(stub):
    i = stub.rfind("_")
    return stub[:i] if i > 0 else stub


def keep_rec(rec, retain):
    h = hashlib.md5(("partialneg|" + rec).encode()).digest()
    return (int.from_bytes(h[:8], "big") / 2 ** 64) < retain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=4)
    ap.add_argument("--retain", type=float, default=0.25)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    src = SRC % a.fold
    dst = "yolo_dataset_merged4s_pneg%02d_clean_fold%d" % (round(a.retain * 100), a.fold)
    man = json.load(open(MANIFEST))
    ann = {r["rec_id"] for r in man["recordings"] if r["csv"]}

    report = {"fold": a.fold, "retain": a.retain, "source": src, "dest": dst,
              "splits": {}}
    for split in ("train", "val", "test"):
        si = os.path.join(src, "images", split)
        sl = os.path.join(src, "labels", split)
        names = sorted(os.listdir(si))
        filt = (split == "train")
        keep = []
        for n in names:
            r = rec_id_of(n[:-4])
            if not filt or r in ann or keep_rec(r, a.retain):
                keep.append(n)
        nrec = len({rec_id_of(n[:-4]) for n in keep})
        print("%-6s kept %7d / %7d images  (%5d recordings)%s"
              % (split, len(keep), len(names), nrec,
                 "  [UNFILTERED]" if not filt else ""))
        report["splits"][split] = {"kept": len(keep), "total": len(names),
                                   "recordings": nrec, "filtered": filt}
        if a.dry_run:
            continue
        di, dl = os.path.join(dst, "images", split), os.path.join(dst, "labels", split)
        os.makedirs(di, exist_ok=True)
        os.makedirs(dl, exist_ok=True)
        for n in keep:
            d = os.path.join(di, n)
            if not os.path.lexists(d):
                os.symlink(os.path.realpath(os.path.join(si, n)), d)
            s_l = os.path.join(sl, n[:-4] + ".txt")
            d_l = os.path.join(dl, n[:-4] + ".txt")
            if os.path.exists(s_l) and not os.path.exists(d_l):
                shutil.copyfile(s_l, d_l)
    if not a.dry_run:
        y = open(os.path.join(src, "data.yaml")).read()
        y = y.replace(os.path.abspath(src), os.path.abspath(dst))
        open(os.path.join(dst, "data.yaml"), "w").write(y)
        json.dump(report, open("prep_fold_partialneg_report.json", "w"), indent=1)
        print("\nwrote %s" % dst)


if __name__ == "__main__":
    main()
