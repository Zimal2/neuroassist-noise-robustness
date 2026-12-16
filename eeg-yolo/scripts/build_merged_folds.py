"""
RECORDING-WISE 5-FOLD SPLIT OVER THE MERGED CORPUS
==================================================
Same protocol as datasetPrep.patient_fold_split, rebuilt for the merged corpus
because eeg_data/patient_folds.json is keyed on the OLD filenames and covers
only 1,060 of the 5,456 recordings.

  * a recording belongs to exactly ONE fold, so no window (and no augmented
    copy of a window) can straddle the train/test boundary
  * recordings are stratified by the globally RAREST class they contain, so the
    21 Polyspike recordings are spread across folds instead of piling into one
  * strata are round-robined with a rotating offset so fold 0 does not collect
    the remainder of every stratum

IMPORTANT: rarity is ranked on ORIGINAL box counts only. Ranking on augmented
counts would make the split depend on the augmentation scheme, which is what
made the previous control runs non-comparable.

Writes eeg_data/merged_folds.json  {rec_id: fold}

--clean builds the split from the filtered indices written by
filter_clipped_recordings.py (recordings whose annotation clock does not map
onto their EDF are gone) and writes eeg_data/merged_folds_clean.json instead.
Rarity ranking still comes from the FULL-corpus box counts: it is only an
ordering, dropping ~10% of boxes does not reorder it, and keeping it fixed
means the clean split stays comparable to the runs that came before.
"""

import os
import json
import argparse
import collections
import numpy as np

MANIFEST = "eeg_data/merged_manifest.json"

N_FOLDS = 5
RANDOM_SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true",
                    help="use the clipped-recording-filtered annotations")
    ap.add_argument("--seven", action="store_true",
                    help="use the 7-class annotations")
    ap.add_argument("--four-sec", action="store_true", dest="four_sec",
                    help="use the 4-second 3-class annotations")
    ap.add_argument("--inherit", action="store_true",
                    help="with --clean: keep every surviving recording in the "
                         "fold it already had, instead of re-striping from "
                         "scratch. Use this for the clipped-recording ablation "
                         "- a fresh stripe reshuffles survivors between splits, "
                         "so the run would differ by both the corpus AND the "
                         "split, and neither effect could be read off alone.")
    args = ap.parse_args()
    if args.inherit and not args.clean:
        raise SystemExit("--inherit only makes sense with --clean")
    if args.seven and args.four_sec:
        raise SystemExit("--seven and --four-sec are different corpora")

    tag7 = "7" if args.seven else ("4s" if args.four_sec else "")
    tagc = "_clean" if args.clean else ""
    ANN = "eeg_data/merged_annotations%s%s.json" % (tag7, tagc)
    OUT = "eeg_data/merged_folds%s%s.json" % (tag7, tagc)
    if not os.path.exists(ANN):
        raise SystemExit("%s not found - run filter_clipped_recordings.py first"
                         % ANN)
    print("annotations: %s\nfolds out  : %s\n" % (ANN, OUT))

    with open(ANN) as fh:
        A = json.load(fh)
    class_map = A["class_map"]
    inv = {str(v): k for k, v in class_map.items()}

    # ---- per-recording class presence + global box counts -----------------
    classes_of = collections.defaultdict(set)
    box_counts = collections.Counter()
    win_of = collections.Counter()
    for w in A["windows"]:
        win_of[w["rec_id"]] += 1
        for c in w["classes"]:
            classes_of[w["rec_id"]].add(inv[c])
    # exact box counts come from the build report (full corpus - see docstring)
    with open("eeg_data/merged_build%s_report.json" % tag7) as fh:
        box_counts.update(json.load(fh)["boxes"])

    recs = sorted(win_of)
    print("recordings with >=1 kept window: %d" % len(recs))
    print("global box counts (rarity ranking): %s"
          % sorted(box_counts.items(), key=lambda x: x[1]))

    # ---- stratum = globally rarest class present --------------------------
    def stratum(rid):
        present = classes_of.get(rid, set())
        if not present:
            return "Normal"
        return min(present, key=lambda c: box_counts[c])

    strat = {r: stratum(r) for r in recs}
    counts = collections.Counter(strat.values())
    print("\nrecordings per stratum:")
    for c, n in sorted(counts.items(), key=lambda x: x[1]):
        print("  %-24s %5d" % (c, n))

    # ---- inherit the existing assignment, minus the dropped recordings -----
    if args.inherit:
        prev_path = "eeg_data/merged_folds%s.json" % tag7
        if not os.path.exists(prev_path):
            raise SystemExit("--inherit needs %s" % prev_path)
        with open(prev_path) as fh:
            prev = json.load(fh)
        missing = [r for r in recs if r not in prev]
        if missing:
            raise SystemExit("%d surviving recordings are absent from %s "
                             "(e.g. %s) - cannot inherit"
                             % (len(missing), prev_path, missing[:3]))
        fold_of = {r: prev[r] for r in recs}
        print("\ninherited fold assignment from %s" % prev_path)
        print("  recordings %d -> %d  (dropped %d)"
              % (len(prev), len(fold_of), len(prev) - len(fold_of)))
        dropped = collections.Counter(prev[r] for r in prev if r not in fold_of)
        print("  dropped per fold: %s"
              % {f: dropped[f] for f in range(N_FOLDS)})
        with open(OUT, "w") as fh:
            json.dump(fold_of, fh, indent=1, sort_keys=True)
        print("\nwrote %s (%d recordings)" % (OUT, len(fold_of)))
        verify(A, class_map, inv, fold_of, recs)
        return

    # ---- round-robin each stratum, rotating offset ------------------------
    rng = np.random.RandomState(RANDOM_SEED)
    fold_of = {}
    offset = 0
    for c in sorted(counts):
        fs = sorted(r for r in recs if strat[r] == c)
        rng.shuffle(fs)
        for i, r in enumerate(fs):
            fold_of[r] = (offset + i) % N_FOLDS
        offset = (offset + len(fs)) % N_FOLDS

    with open(OUT, "w") as fh:
        json.dump(fold_of, fh, indent=1, sort_keys=True)
    print("\nwrote %s (%d recordings)" % (OUT, len(fold_of)))
    verify(A, class_map, inv, fold_of, recs)


def verify(A, class_map, inv, fold_of, recs):
    # ---- verification ------------------------------------------------------
    print("\n" + "=" * 78)
    print("VERIFICATION")
    print("=" * 78)
    assert set(fold_of) == set(recs), "fold map does not cover every recording"
    assert all(0 <= v < N_FOLDS for v in fold_of.values()), "bad fold id"
    print("every recording assigned to exactly one fold: OK")

    per_fold_recs = collections.Counter(fold_of.values())
    per_fold_win = collections.Counter()
    per_fold_box = collections.defaultdict(collections.Counter)
    per_fold_evwin = collections.Counter()
    for w in A["windows"]:
        f = fold_of[w["rec_id"]]
        per_fold_win[f] += 1
        if w["n_boxes"]:
            per_fold_evwin[f] += 1
        for c in w["classes"]:
            per_fold_box[f][inv[c]] += 1

    print("\n%-6s %8s %9s %10s   %s" % ("fold", "recs", "windows", "event win",
                                        "recordings per class"))
    for f in range(N_FOLDS):
        cls = " ".join("%s:%d" % (k[:11], len({w["rec_id"] for w in A["windows"]
                                               if fold_of[w["rec_id"]] == f
                                               and str(class_map[k]) in w["classes"]}))
                       for k in class_map)
        print("  %-4d %8d %9d %10d   %s"
              % (f, per_fold_recs[f], per_fold_win[f], per_fold_evwin[f], cls))

    # a rare class present in only one fold makes that fold's AP meaningless
    print("\nper-class recording spread across folds:")
    bad = []
    for k, cid in class_map.items():
        spread = [len({w["rec_id"] for w in A["windows"]
                       if fold_of[w["rec_id"]] == f and str(cid) in w["classes"]})
                  for f in range(N_FOLDS)]
        flag = "" if min(spread) > 0 else "   <-- ABSENT FROM A FOLD"
        if min(spread) == 0:
            bad.append(k)
        print("  %-24s %s%s" % (k, spread, flag))
    if bad:
        print("\n  WARNING: %s missing from at least one fold; per-class AP for "
              "those folds is undefined and must be excluded from the mean."
              % ", ".join(bad))


if __name__ == "__main__":
    main()
