"""
DROP RECORDINGS WHOSE ANNOTATION CLOCK DOES NOT MAP ONTO THEIR EDF
=================================================================
WHY
---
Event times come from wall-clock strings in the CSV minus that CSV's
'File Start' column (loadWindows.parse_csv_events). For most recordings that
anchor is right. For a subset of the NMT-4K mh_* files it is not: the CSV
annotates a session running to ~4,000 s while the EDF we have is only 300-500 s
long.

Those EDFs are NOT prefixes of the annotated session. Sliding a recording's
Low Voltage boxes and looking for the amplitude minimum puts the best offset
at 0 s for 7/12 clean recordings but for 0/11 of these (median |offset| 320 s,
many pinned at the +-400 s search edge). So the clip starts at an unknown point
in the session and EVERY box on such a recording is displaced, not merely the
ones that fall off the end.

Content agrees: Low Voltage boxes land on signal 23% quieter than baseline on
clean recordings (88.6% directional agreement) but only 7% quieter on these
(68.1%); Delta agreement falls 64.9% -> 30.9%.

WHAT THIS DOES
--------------
Flags every annotated recording with  max(event_end) > TOL * duration_sec  and
writes filtered copies of the annotation/aug indices with those recordings
removed. Nothing is re-rendered and nothing existing is overwritten - the
originals stay on disk so the drop is a single-variable change.

They are dropped ENTIRELY rather than demoted to background: they contain real
events, so keeping the images without boxes would train the model to call those
patterns negative.

Usage:
    python3 filter_clipped_recordings.py            # audit + write clean indices
    python3 filter_clipped_recordings.py --audit    # report only, write nothing
"""

import argparse
import collections
import json
import os

import numpy as np
import pandas as pd

# EEG_LABEL_PARSER (added 2026-11-25): which CSV parser to use. Default is the
# current loadWindows; set EEG_LABEL_PARSER=loadWindows_prefix_20260924 to rebuild
# the pre-2026-09-24 baseline corpus that every recorded result was trained on.
import importlib
LW = importlib.import_module(os.environ.get("EEG_LABEL_PARSER", "loadWindows"))

MANIFEST = "eeg_data/merged_manifest.json"
TOL = 1.05                     # 5% slack for rounding in duration_sec

# (annotations in, annotations out, label dir, build report) - entries whose
# input is absent are skipped, so the same script serves the 10 s builds and the
# 4 s one without a flag.
PAIRS = [
    ("eeg_data/merged_annotations.json", "eeg_data/merged_annotations_clean.json",
     "yolo_labels_merged", "eeg_data/merged_build_report.json"),
    ("eeg_data/merged_annotations7.json", "eeg_data/merged_annotations7_clean.json",
     "yolo_labels_merged7", "eeg_data/merged_build7_report.json"),
    ("eeg_data/merged_annotations4s.json", "eeg_data/merged_annotations4s_clean.json",
     "yolo_labels_merged4s", "eeg_data/merged_build4s_report.json"),
]
AUG_IN, AUG_OUT = ("eeg_data/merged_aug_index.json",
                   "eeg_data/merged_aug_index_clean.json")
OUT_LIST = "eeg_data/clipped_recordings.json"


# ----------------------------------------------------------------- detection
def find_clipped():
    man = json.load(open(MANIFEST))
    recs = man["recordings"]
    clipped, diag, n_ann = {}, [], 0
    for r in recs:
        if not r.get("csv"):
            continue
        n_ann += 1
        try:
            _, evs = LW.parse_csv_events(r["csv"])
        except Exception:
            continue
        if not evs:
            continue
        dur = r["duration_sec"]
        hi = max(e["event_end"] for e in evs)
        lo = min(e["event_start"] for e in evs)
        ratio = hi / dur if dur else float("inf")
        if ratio > TOL:
            clipped[r["rec_id"]] = dict(dur=dur, csv_span=round(hi, 1),
                                        ratio=round(ratio, 3),
                                        first_event=round(lo, 1),
                                        n_events=len(evs),
                                        source=r.get("csv_source"))
        diag.append(ratio)
    return clipped, n_ann, np.array(diag)


# -------------------------------------------------------------------- report
def boxes_removed(clipped, label_dir, class_names):
    """Exact box counts lost, by reading only the affected label files.

    yolo_labels_merged holds ORIGINALS **and** augmented copies, while the build
    report's totals are originals-only. Counting both against that total would
    overstate the loss, so the two are tallied separately."""
    if not os.path.isdir(label_dir):
        return None, None, 0, 0
    orig, aug = collections.Counter(), collections.Counter()
    n_o = n_a = 0
    for fn in os.listdir(label_dir):
        if fn.rsplit("_w", 1)[0] not in clipped:
            continue
        is_aug = "_ca" in fn
        n_a, n_o = (n_a + 1, n_o) if is_aug else (n_a, n_o + 1)
        tgt = aug if is_aug else orig
        with open(os.path.join(label_dir, fn)) as fh:
            for line in fh:
                if line.strip():
                    tgt[class_names[int(line.split()[0])]] += 1
    return orig, aug, n_o, n_a


def report(clipped, n_ann, ratios):
    print("=" * 78)
    print("CLIPPED-RECORDING AUDIT")
    print("=" * 78)
    print("annotated recordings scanned : %d" % n_ann)
    print("flagged (CSV span > %.2fx EDF): %d (%.1f%%)"
          % (TOL, len(clipped), 100.0 * len(clipped) / max(n_ann, 1)))
    by_src = collections.Counter(v["source"] for v in clipped.values())
    print("by annotation source         : %s" % dict(by_src))
    pref = collections.Counter(k.split("_")[0] for k in clipped)
    print("by rec_id prefix             : %s" % dict(pref))
    if len(ratios):
        print("span/duration percentiles    : "
              + "  ".join("p%d=%.2f" % (q, np.percentile(ratios, q))
                          for q in (50, 75, 90, 95, 99)))

    for ann_in, _, lab, rep_path in PAIRS:
        if not os.path.exists(ann_in):
            continue
        A = json.load(open(ann_in))
        names = [c for c, _ in sorted(A["class_map"].items(), key=lambda x: x[1])]
        wins = A["windows"]
        keep = [w for w in wins if w["rec_id"] not in clipped]
        drop = [w for w in wins if w["rec_id"] in clipped]
        ev_drop = sum(1 for w in drop if w["n_boxes"])

        print("\n" + "-" * 78)
        print("%s  (%d classes)" % (ann_in, len(names)))
        print("-" * 78)
        print("  windows      %6d -> %6d   (-%d, -%.1f%%)"
              % (len(wins), len(keep), len(drop), 100.0 * len(drop) / len(wins)))
        print("  event windows %5d -> %6d   (-%d)"
              % (sum(1 for w in wins if w["n_boxes"]),
                 sum(1 for w in keep if w["n_boxes"]), ev_drop))

        lost, lost_aug, n_o, n_a = boxes_removed(clipped, lab, names)
        if lost is not None and os.path.exists(rep_path):
            rep = json.load(open(rep_path))
            print("  ORIGINAL boxes lost from %s (%d original label files):"
                  % (lab, n_o))
            print("    %-24s %10s %10s %8s" % ("class", "before", "after", "lost"))
            grand_b = grand_l = 0
            for n in names:
                b, l = rep["boxes"].get(n, 0), lost.get(n, 0)
                grand_b += b
                grand_l += l
                print("    %-24s %10d %10d %7.1f%%"
                      % (n, b, b - l, 100.0 * l / max(b, 1)))
            print("    %-24s %10d %10d %7.1f%%"
                  % ("TOTAL", grand_b, grand_b - grand_l,
                     100.0 * grand_l / max(grand_b, 1)))
            if n_a:
                print("  augmented copies also dropped (train-only): %d files, "
                      "%d boxes" % (n_a, sum(lost_aug.values())))
                print("    per class: %s"
                      % "  ".join("%s:%d" % (k[:11], lost_aug[k])
                                  for k in names if lost_aug[k]))

        # the number that actually gates per-class learnability
        rec_before = collections.defaultdict(set)
        rec_after = collections.defaultdict(set)
        inv = {str(v): k for k, v in A["class_map"].items()}
        for w in wins:
            for c in w["classes"]:
                rec_before[inv[c]].add(w["rec_id"])
                if w["rec_id"] not in clipped:
                    rec_after[inv[c]].add(w["rec_id"])
        print("\n  RECORDINGS per class (the 30+ threshold for a usable class):")
        print("    %-24s %8s %8s %8s" % ("class", "before", "after", "delta"))
        for n in names:
            b, a = len(rec_before[n]), len(rec_after[n])
            flag = ""
            if a < 30 <= b:
                flag = "   <-- FALLS BELOW 30"
            elif a < 30:
                flag = "   (already under 30)"
            print("    %-24s %8d %8d %+8d%s" % (n, b, a, a - b, flag))


# --------------------------------------------------------------------- write
def write_clean(clipped):
    json.dump({"tol": TOL, "n": len(clipped), "recordings": clipped},
              open(OUT_LIST, "w"), indent=1, sort_keys=True)
    print("\nwrote %s (%d recordings)" % (OUT_LIST, len(clipped)))

    for ann_in, ann_out, _, _ in PAIRS:
        if not os.path.exists(ann_in):
            continue
        A = json.load(open(ann_in))
        A["windows"] = [w for w in A["windows"] if w["rec_id"] not in clipped]
        A["excluded_recordings"] = sorted(clipped)
        json.dump(A, open(ann_out, "w"))
        print("wrote %s (%d windows)" % (ann_out, len(A["windows"])))

    if os.path.exists(AUG_IN):
        G = json.load(open(AUG_IN))
        n0 = len(G["aug"])
        G["aug"] = [a for a in G["aug"] if a["rec_id"] not in clipped]
        json.dump(G, open(AUG_OUT, "w"))
        print("wrote %s (%d -> %d aug copies)" % (AUG_OUT, n0, len(G["aug"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", help="report only")
    args = ap.parse_args()

    clipped, n_ann, ratios = find_clipped()
    report(clipped, n_ann, ratios)
    if args.audit:
        print("\n--audit: nothing written")
        return
    write_clean(clipped)
    print("\nNext:")
    print("  python3 build_merged_folds.py --clean")
    print("  python3 prep_merged_fold.py --fold 0 --clean")


if __name__ == "__main__":
    main()
