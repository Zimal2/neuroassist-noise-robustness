"""
EXTEND THE MERGED CORPUS FROM 5 TO 7 CLASSES
============================================
Adds Theta Wave (161 recordings, 6,861 events) and Low Voltage (105 recordings,
6,972 events). Both clear the recording count where the current classes actually
learn - Theta Wave has MORE recordings than Sharp Wave, which is kept.

Not a rebuild. Waveform images do not depend on labels, so:
  * the 91,321 existing renders are reused as-is
  * only the 9,391 windows that contain a Theta/Low-Voltage event and were not
    already kept (they were unsampled background) are rendered
  * the two new classes are APPENDED as ids 5 and 6, so every box id already
    written stays valid

SAFE TO RUN WHILE run_merged_cv.sh IS TRAINING:
  * writes labels to yolo_labels_merged7/, never to yolo_labels_merged/, which
    run_merged_cv.sh is still reading to build folds 1-4
  * only ADDS files to eeg_images_merged/; fold builds enumerate from
    merged_annotations.json, not from the directory listing, so extra files are
    invisible to them
  * defaults to 4 workers so the training dataloader keeps its cores

Usage:
    python3 extend_to_7class.py --dry-run
    python3 extend_to_7class.py --workers 4
"""

import matplotlib
matplotlib.use("Agg")

import os
import sys
import json
import time
import math
import shutil
import argparse
import collections
import multiprocessing as mp

import numpy as np
import mne

import build_merged_dataset as B
import loadWindows as LW

mne.set_log_level("ERROR")

MANIFEST = "eeg_data/merged_manifest.json"
ANN5 = "eeg_data/merged_annotations.json"
ANN7 = "eeg_data/merged_annotations7.json"
OUT_LABELS7 = "yolo_labels_merged7"
REPORT = "eeg_data/merged_build7_report.json"

NEW_CLASSES = ["Theta Wave", "Low Voltage"]
CLASS_MAP7 = dict(B.CLASS_MAP)
for _c in NEW_CLASSES:
    CLASS_MAP7[_c] = len(CLASS_MAP7)


def events_of(rec):
    if not rec["csv"]:
        return []
    try:
        _, evs = LW.parse_csv_events(rec["csv"])
    except Exception:
        return []
    return [e for e in evs if e["label"] in CLASS_MAP7]


def label_lines(events, w0):
    lines = []
    for e in events:
        st = max(0.0, e["event_start"] - w0)
        en = min(B.WINDOW_SEC, e["event_end"] - w0)
        if en - st < B.MIN_BOX_SEC:
            continue
        cid = CLASS_MAP7[e["label"]]
        xc = min(max(((st + en) / 2) / B.WINDOW_SEC, 0.0), 1.0)
        wd = min(max((en - st) / B.WINDOW_SEC, 0.0), 1.0)
        bbox = B.channels_y_bbox(
            B.resolve_channel_indices(e.get("channel"), B.STD_CHANNELS),
            len(B.STD_CHANNELS))
        yc, ht = bbox if bbox else (0.5, 1.0)
        lines.append("%d %.6f %.6f %.6f %.6f" % (cid, xc, yc, wd, ht))
    return lines


def process_recording(job):
    """Write 7-class labels for every kept window of one recording, and render
    any window that is newly kept because of the two added classes."""
    rec, keep_idx, to_render = job
    rid = rec["rec_id"]
    out = {"rec_id": rid, "windows": [], "rendered": 0, "error": None,
           "boxes": collections.Counter()}
    try:
        events = rec["_events"]
        data = sfreq = None
        if to_render:
            raw = mne.io.read_raw_edf(rec["edf"], preload=True, verbose=False)
            names = {n.strip().upper(): n for n in raw.ch_names}
            if any(c not in names for c in B.STD_CHANNELS):
                out["error"] = "missing channels"
                return out
            raw.pick([names[c] for c in B.STD_CHANNELS])
            data = raw.get_data(units="uV")
            sfreq = float(raw.info["sfreq"])

        for widx in sorted(keep_idx):
            w0 = widx * B.WINDOW_SEC
            w1 = w0 + B.WINDOW_SEC
            in_win = [e for e in events
                      if e["event_start"] < w1 and e["event_end"] > w0]
            lines = label_lines(in_win, w0)
            stub = "%s_w%04d" % (rid, widx)

            if widx in to_render:
                ws = int(B.WINDOW_SEC * sfreq)
                s0 = int(w0 * sfreq)
                win = data[:, s0:s0 + ws]
                if win.shape[1] != ws:
                    continue
                B.render_window(win, os.path.join(B.OUT_IMAGES, stub + ".jpg"))
                out["rendered"] += 1

            with open(os.path.join(OUT_LABELS7, stub + ".txt"), "w") as fh:
                fh.write("\n".join(lines))
                if lines:
                    fh.write("\n")
            for l in lines:
                out["boxes"][int(l.split()[0])] += 1
            out["windows"].append({"stub": stub, "rec_id": rid, "window_idx": widx,
                                   "n_boxes": len(lines),
                                   "classes": sorted({l.split()[0] for l in lines})})
        if data is not None:
            del data
    except Exception as e:
        out["error"] = repr(e)
    out["boxes"] = dict(out["boxes"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    with open(MANIFEST) as fh:
        man = json.load(fh)
    with open(ANN5) as fh:
        A5 = json.load(fh)

    kept5 = collections.defaultdict(set)
    for w in A5["windows"]:
        kept5[w["rec_id"]].add(w["window_idx"])

    print("=" * 78)
    print("EXTEND 5 -> 7 CLASSES%s" % ("   [DRY RUN]" if args.dry_run else ""))
    print("  added: %s  (ids %s)"
          % (", ".join(NEW_CLASSES), [CLASS_MAP7[c] for c in NEW_CLASSES]))
    print("=" * 78)

    jobs = []
    n_new_total = 0
    for rec in man["recordings"]:
        rec["_events"] = events_of(rec)
        keep = set(kept5.get(rec["rec_id"], set()))
        new = set()
        if rec["_events"] and rec["duration_sec"]:
            n_win = int(rec["duration_sec"] // B.WINDOW_SEC)
            for e in rec["_events"]:
                if e["label"] not in NEW_CLASSES:
                    continue
                i0 = max(0, int(math.floor(e["event_start"] / B.WINDOW_SEC)))
                i1 = min(n_win - 1,
                         int(math.ceil(e["event_end"] / B.WINDOW_SEC)) - 1)
                for i in range(i0, i1 + 1):
                    if (i * B.WINDOW_SEC < e["event_end"]
                            and (i + 1) * B.WINDOW_SEC > e["event_start"]
                            and i not in keep):
                        new.add(i)
        keep |= new
        n_new_total += len(new)
        if keep:
            jobs.append((rec, keep, new))

    print("  recordings touched   : %d" % len(jobs))
    print("  windows total (7cls) : %d" % sum(len(j[1]) for j in jobs))
    print("  windows already rendered: %d" % (sum(len(j[1]) for j in jobs) - n_new_total))
    print("  windows to render NEW: %d" % n_new_total)
    if args.dry_run:
        print("\n(dry run)")
        return

    os.makedirs(OUT_LABELS7, exist_ok=True)
    results = []
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process_recording, jobs, chunksize=4)):
            results.append(r)
            if (i + 1) % 400 == 0 or i + 1 == len(jobs):
                print("  %5d/%d recordings  %6d rendered  %5.1f min"
                      % (i + 1, len(jobs), sum(x["rendered"] for x in results),
                         (time.time() - t0) / 60))

    wins = [w for r in results for w in r["windows"]]
    boxes = collections.Counter()
    for r in results:
        for k, v in r["boxes"].items():
            boxes[int(k)] += v
    errs = [r for r in results if r["error"]]
    inv = {v: k for k, v in CLASS_MAP7.items()}

    print("\n" + "=" * 78)
    print("DONE  (%.1f min)" % ((time.time() - t0) / 60))
    print("  windows with 7-class labels: %d" % len(wins))
    print("  newly rendered images      : %d" % sum(r["rendered"] for r in results))
    print("  failures                   : %d" % len(errs))
    for e in errs[:10]:
        print("     %-24s %s" % (e["rec_id"], e["error"]))
    print("\n  %-24s %8s" % ("class", "boxes"))
    for cid in sorted(inv):
        print("  %-24s %8d%s" % (inv[cid], boxes[cid],
                                 "   <- NEW" if inv[cid] in NEW_CLASSES else ""))
    print("  %-24s %8d" % ("TOTAL", sum(boxes.values())))

    with open(ANN7, "w") as fh:
        json.dump({"class_map": CLASS_MAP7, "window_sec": B.WINDOW_SEC,
                   "channels": B.STD_CHANNELS, "windows": wins}, fh)
    with open(REPORT, "w") as fh:
        json.dump({"class_map": CLASS_MAP7, "n_windows": len(wins),
                   "n_rendered": sum(r["rendered"] for r in results),
                   "boxes": {inv[k]: v for k, v in boxes.items()},
                   "failures": [(e["rec_id"], e["error"]) for e in errs]}, fh, indent=1)
    print("\nwrote %s and %s" % (ANN7, REPORT))
    print("NOTE: yolo_labels_merged/ untouched - the running CV is unaffected.")


if __name__ == "__main__":
    main()
