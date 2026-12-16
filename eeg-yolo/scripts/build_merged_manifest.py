"""
MERGED CORPUS MANIFEST  (NMT_events + NMT-4K)
=============================================
Builds ONE deduplicated list of recordings with an explicit annotation source
per recording. Writes eeg_data/merged_manifest.json. Reads only EDF headers and
annotation CSVs - no signal data, no images, nothing destructive.

Policy decisions baked in (each verified against the data, see docstrings):

  DEDUP     116 old recordings re-appear in NMT-4K as mh_2020_<id>, verified by
            equal (n_records, record duration) plus median channel correlation
            0.957-1.000 on the decoded signal. Each is kept ONCE.

  PROVENANCE For the 88 duplicated recordings that carry annotations in BOTH
            sets, the OLD csv wins: it is denser in every one of the 5 classes
            (DSW 2787>2436, SW 989>851, SSW 1177>0, SaW 2523>1358, Poly 1=1).
            NMT-4K annotates none of them as Sharp and Slow Wave, so preferring
            NMT-4K here would delete 1,177 of the project's 1,838 SSW boxes.

  CLASSES   Only the 5 classes already in eeg_data/class_mapping.pkl are kept.
            Every other event type present in NMT-4K (Theta Wave, Low Voltage,
            Triphasic, GPED, Burst Suppression, Alpha Coma, ...) is dropped, as
            requested.

  LABEL FIX A recording is 'abnormal' if it carries >=1 kept-class event, not by
            which folder it sits in. 23 recordings in the old normal/ folder are
            labelled Abnormal by NMT-4K and carry annotated events there; the
            old pipeline fed them to the model as pure-Normal background.
"""

import os
import re
import sys
import json
import glob
import math
import hashlib
import collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# EEG_LABEL_PARSER (added 2026-11-25): which CSV parser to use. Default is the
# current loadWindows; set EEG_LABEL_PARSER=loadWindows_prefix_20260924 to rebuild
# the pre-2026-09-24 baseline corpus that every recorded result was trained on.
import importlib
LW = importlib.import_module(os.environ.get("EEG_LABEL_PARSER", "loadWindows"))

NMT4K = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG"
OLD_EDF = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view"
OLD_CSV = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/csv"
OUT = "eeg_data/merged_manifest.json"
DUP_REPORT = "eeg_data/merged_duplicates.json"

WINDOW_SEC = 10.0
KEEP_CLASSES = ["Delta Slow Wave", "Polyspike", "Sharp Wave",
                "Sharp and Slow Wave", "Spike and Wave"]

# Duplicate pairs confirmed at SIGNAL level by eeg_data/verified_duplicates.json.
# The bare id rule (old <N> -> mh_2020_<N:07d>) matches 122 pairs, but 6 of them
# are coincidental id collisions whose signals do not match - those are genuinely
# different recordings and must be KEPT. Only the 116 verified pairs are dropped.
VERIFIED_DUPS = "eeg_data/verified_duplicates.json"

# EDF files in NMT-4K that are header-only stubs or have an unreadable record
# count - excluded up front so they never reach mne.
BAD_EDF = {"mh_2024_0004036", "mh_2024_0004037", "mh_2024_0004038"}


# --------------------------------------------------------------------------
def edf_header(path):
    """(duration_seconds, n_signals) from the 256-byte EDF header."""
    try:
        with open(path, "rb") as fh:
            h = fh.read(256)
        n_rec = int(h[236:244].decode("ascii", "replace").strip())
        dur = float(h[244:252].decode("ascii", "replace").strip())
        n_sig = int(h[252:256].decode("ascii", "replace").strip())
        if n_rec <= 0 or dur <= 0:
            return None, n_sig
        return n_rec * dur, n_sig
    except Exception:
        return None, None


def kept_events(csv_path):
    """Events of the 5 kept classes, via the project's own parse_csv_events."""
    if not csv_path or not os.path.exists(csv_path):
        return []
    try:
        _, evs = LW.parse_csv_events(csv_path)
    except Exception as e:
        print("  ! CSV parse failed %s: %s" % (os.path.basename(csv_path), e))
        return []
    return [e for e in evs if e["label"] in KEEP_CLASSES]


def window_hits(dur, evs):
    """(n_windows, set of window indices containing an event, per-class boxes)."""
    if not dur or dur < WINDOW_SEC:
        return 0, set(), collections.Counter()
    n_win = int(dur // WINDOW_SEC)
    hit, boxes = set(), collections.Counter()
    for e in evs:
        s, t = e["event_start"], e["event_end"]
        if t <= 0 or s >= dur:
            continue
        i0 = max(0, int(math.floor(s / WINDOW_SEC)))
        i1 = min(n_win - 1, int(math.ceil(t / WINDOW_SEC)) - 1)
        for i in range(i0, i1 + 1):
            if i * WINDOW_SEC < t and (i + 1) * WINDOW_SEC > s:
                hit.add(i)
                boxes[e["label"]] += 1
    return n_win, hit, boxes


# --------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("MERGED MANIFEST  -  NMT_events + NMT-4K")
    print("=" * 78)

    nmt4k_ids = set()
    entries = {}          # rec_id -> record

    # ---- NMT-4K -----------------------------------------------------------
    for split in ("train", "evaluation"):
        for lab in ("abnormal", "normal"):
            for p in sorted(glob.glob(os.path.join(NMT4K, split, lab, "edf", "*.edf"))):
                rid = os.path.basename(p)[:-4]
                nmt4k_ids.add(rid)
                if rid in BAD_EDF:
                    continue
                c = os.path.join(NMT4K, split, lab, "annotations", rid + ".csv")
                entries[rid] = {
                    "rec_id": rid, "edf": p,
                    "csv": c if os.path.exists(c) else None,
                    "csv_source": "nmt4k" if os.path.exists(c) else None,
                    "source": "nmt4k", "nmt4k_split": split,
                    "folder_label": lab,
                }
    print("NMT-4K recordings indexed: %d (excluded %d bad EDF)"
          % (len(entries), len(BAD_EDF)))

    # ---- old set, skipping content duplicates -----------------------------
    with open(VERIFIED_DUPS) as fh:
        vd = json.load(fh)
    twin_of = {d[0]: d[1] for tag in ("abnormal", "normal") for d in vd[tag]["dup"]}
    print("signal-verified duplicate pairs: %d" % len(twin_of))

    dup_pairs, kept_old, dup_reannotated = [], 0, 0
    unreadable_old = []
    for lab in ("abnormal", "normal"):
        for p in sorted(glob.glob(os.path.join(OLD_EDF, lab, "*.edf"))):
            num = os.path.basename(p)[:-4]
            twin = twin_of.get(num)
            oc = os.path.join(OLD_CSV, str(int(num)) + ".csv")
            oc = oc if os.path.exists(oc) else None

            if twin and twin in nmt4k_ids:
                dup_pairs.append({"old": num, "nmt4k": twin,
                                  "old_folder": lab, "old_csv": bool(oc)})
                if twin in entries:
                    entries[twin]["dup_of_old"] = num
                    entries[twin]["dup_of_old_folder"] = lab
                    # PROVENANCE: the old annotation is denser -> it wins.
                    if oc:
                        entries[twin]["csv"] = oc
                        entries[twin]["csv_source"] = "old(denser on overlap)"
                        dup_reannotated += 1
                continue

            # 2026-11-25: on this host's copy of NMT-Events every normal EDF and
            # 10 abnormal ones are unreadable (no EDF header, random bytes). An
            # unreadable non-duplicate can contribute nothing - skip it and say so.
            with open(p, "rb") as fh:
                if fh.read(8) != b"0       ":
                    unreadable_old.append(lab + "/" + num)
                    continue

            rid = "old_" + num
            entries[rid] = {
                "rec_id": rid, "edf": p, "csv": oc,
                "csv_source": "old" if oc else None,
                "source": "old", "nmt4k_split": None, "folder_label": lab,
            }
            kept_old += 1

    print("old recordings: %d duplicates dropped, %d kept as new"
          % (len(dup_pairs), kept_old))
    print("   unreadable old EDFs skipped (not duplicates): %d  %s"
          % (len(unreadable_old), [u for u in unreadable_old if u.startswith("abnormal")]))
    print("   of the dropped duplicates, %d handed their (denser) annotation "
          "to the NMT-4K copy" % dup_reannotated)

    # ---- parse annotations, count windows ---------------------------------
    print("\nparsing annotations + EDF headers for %d recordings..." % len(entries))
    boxes_total = collections.Counter()
    recs_per_class = collections.defaultdict(set)
    n_no_dur = 0
    tot_win = tot_ev_win = 0

    for rid, r in entries.items():
        dur, n_sig = edf_header(r["edf"])
        r["duration_sec"] = dur
        r["n_signals"] = n_sig
        if dur is None:
            n_no_dur += 1
            r["n_windows"] = 0
            r["event_windows"] = []
            r["boxes"] = {}
            r["is_abnormal"] = False
            continue
        evs = kept_events(r["csv"])
        n_win, hit, boxes = window_hits(dur, evs)
        r["n_windows"] = n_win
        r["event_windows"] = sorted(hit)
        r["boxes"] = dict(boxes)
        r["n_events"] = len(evs)
        # label by CONTENT, not by folder
        r["is_abnormal"] = bool(boxes)
        boxes_total.update(boxes)
        for k in boxes:
            recs_per_class[k].add(rid)
        tot_win += n_win
        tot_ev_win += len(hit)

    print("   recordings with unreadable duration: %d" % n_no_dur)

    # ---- report -----------------------------------------------------------
    src = collections.Counter(r["source"] for r in entries.values())
    csrc = collections.Counter(r["csv_source"] for r in entries.values() if r["csv_source"])
    print("\nMERGED CORPUS")
    print("  recordings              : %d   %s" % (len(entries), dict(src)))
    print("  with annotations        : %d   %s"
          % (sum(1 for r in entries.values() if r["csv"]), dict(csrc)))
    print("  with >=1 kept-class event: %d"
          % sum(1 for r in entries.values() if r["is_abnormal"]))
    print("  total 10s windows       : %d" % tot_win)
    print("  windows containing events: %d (%.1f%%)"
          % (tot_ev_win, 100.0 * tot_ev_win / max(tot_win, 1)))

    cur_boxes = {"Delta Slow Wave": 3717, "Spike and Wave": 4208,
                 "Sharp Wave": 1021, "Sharp and Slow Wave": 1838, "Polyspike": 115}
    cur_recs = {"Delta Slow Wave": 55, "Spike and Wave": 69, "Sharp Wave": 11,
                "Sharp and Slow Wave": 22, "Polyspike": 3}
    print("\n  %-24s %8s %8s | %8s %8s" % ("class", "boxes", "recs", "was", "was"))
    for c in KEEP_CLASSES:
        print("  %-24s %8d %8d | %8d %8d"
              % (c, boxes_total[c], len(recs_per_class[c]), cur_boxes[c], cur_recs[c]))

    # Recordings the OLD pipeline fed to the model as pure-Normal background but
    # which actually contain kept-class events. Two sources: (a) old normal/ files
    # that turned out to be duplicates of an annotated NMT-4K abnormal recording,
    # (b) old normal/ files with no annotation at all in either set.
    old_normal_nums = {os.path.basename(p)[:-4]
                       for p in glob.glob(os.path.join(OLD_EDF, "normal", "*.edf"))}
    mis = [r for r in entries.values()
           if r["is_abnormal"] and r.get("dup_of_old") in old_normal_nums]
    print("\n  old normal/ recordings that actually contain events: %d" % len(mis))
    if mis:
        print("     e.g.", [(m["dup_of_old"], m["rec_id"], sum(m["boxes"].values()))
                            for m in mis[:5]])
        print("     total boxes they contribute: %d"
              % sum(sum(m["boxes"].values()) for m in mis))

    os.makedirs("eeg_data", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump({"window_sec": WINDOW_SEC, "keep_classes": KEEP_CLASSES,
                   "recordings": list(entries.values())}, fh)
    with open(DUP_REPORT, "w") as fh:
        json.dump({"rule": "old <N>.edf == NMT-4K mh_2020_<N:07d>",
                   "pairs": dup_pairs}, fh, indent=1)
    print("\nwrote %s  (%d recordings)" % (OUT, len(entries)))
    print("wrote %s  (%d duplicate pairs)" % (DUP_REPORT, len(dup_pairs)))


if __name__ == "__main__":
    main()
