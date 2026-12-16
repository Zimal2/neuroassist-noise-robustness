"""
CLASS-AWARE AUGMENTATION FOR THE MERGED CORPUS
==============================================
Same knob and same guard as make_classaware_aug.py, rebuilt to stream from the
EDF files instead of a 30 GB X_windows.pkl.

  copies per window = max over the classes it contains, so the count is driven
  by the RAREST class present (Polyspike x8 ... common x2)

  in-frame guard: every DRIVING class must retain >= MIN_KEEP_FRAC of the
  overlap it had with the source window, otherwise the offset is rejected

One simplification over the original: because the whole recording is in memory,
a time-shifted window is just a different slice of it. The original had to
concatenate the previous/next windows and pool their events, and fell back to
amplitude+noise whenever a neighbour was missing. Here the only reason to fall
back is hitting the recording boundary or exhausting the guard.

Copies are generated for EVERY event window ONCE, independent of fold. Each
fold's train split then uses only the copies whose SOURCE RECORDING is in that
fold's train set - a copy can never appear in val/test (see prep_merged_fold.py).

Writes eeg_data/merged_aug_index.json and renders into eeg_images_merged/ +
yolo_labels_merged/ alongside the originals.

Usage:
    python3 make_merged_classaware_aug.py --verify    # 12 recordings + stats
    python3 make_merged_classaware_aug.py --workers 12
"""

import matplotlib
matplotlib.use("Agg")

import os
import sys
import json
import time
import random
import argparse
import collections
import multiprocessing as mp

import zlib

import numpy as np
import mne

import build_merged_dataset as B

mne.set_log_level("ERROR")

OUT_INDEX = "eeg_data/merged_aug_index.json"

# THE class-aware knob. RETUNED for the merged corpus.
#
# make_classaware_aug.py used x6 for Sharp Wave, chosen when SW had 1,021 boxes
# and was the second-rarest class. On the merged corpus SW has 13,829 original
# boxes and x6 made it the LARGEST class after augmentation (103,992 against
# 87,781 for Delta Slow Wave) - an over-correction that inverts the imbalance
# the knob exists to fix. Rarity order here is
#   Polyspike 363 < Sharp and Slow 2,622 < Sharp Wave 13,829
#   < Spike and Wave 25,122 < Delta Slow Wave 26,959
# so Sharp Wave now sits at the common-class multiplier.
COPIES_PER_CLASS = {
    "Spike and Wave":      2,
    "Delta Slow Wave":     2,
    "Sharp and Slow Wave": 3,
    "Sharp Wave":          2,
    "Polyspike":           8,
}
DEFAULT_COPIES = 2

MIN_SHIFT_SEC = 1.0
MAX_SHIFT_SEC = 3.0
MIN_KEEP_FRAC = 0.5
MAX_OFFSET_TRIES = 60

AMP_SCALE_RANGE = (0.85, 1.15)
NOISE_STD_FRAC = 0.03
RANDOM_SEED = 42


def win_seed(rid, widx):
    """Deterministic per-window seed. Python's hash() is randomised per process
    for str, so it cannot be used here - the shuffle must be reproducible across
    workers and across runs."""
    return zlib.crc32(("%s|%d" % (rid, widx)).encode()) & 0xFFFFFFFF


def copies_for(classes):
    if not classes:
        return 0
    return max(COPIES_PER_CLASS.get(c, DEFAULT_COPIES) for c in classes)


def driving_classes(classes):
    if not classes:
        return set()
    n = copies_for(classes)
    return {c for c in classes if COPIES_PER_CLASS.get(c, DEFAULT_COPIES) == n}


def overlap(e, s, t):
    return max(0.0, min(e["event_end"], t) - max(e["event_start"], s))


def label_lines(events, w0):
    """YOLO lines for a window starting at w0 - same geometry as the originals."""
    lines, used = [], []
    for e in events:
        st = max(0.0, e["event_start"] - w0)
        en = min(B.WINDOW_SEC, e["event_end"] - w0)
        if en - st < B.MIN_BOX_SEC:
            continue
        cid = B.CLASS_MAP[e["label"]]
        xc = min(max(((st + en) / 2) / B.WINDOW_SEC, 0.0), 1.0)
        wd = min(max((en - st) / B.WINDOW_SEC, 0.0), 1.0)
        bbox = B.channels_y_bbox(
            B.resolve_channel_indices(e.get("channel"), B.STD_CHANNELS),
            len(B.STD_CHANNELS))
        yc, ht = bbox if bbox else (0.5, 1.0)
        lines.append("%d %.6f %.6f %.6f %.6f" % (cid, xc, yc, wd, ht))
        used.append(e["label"])
    return lines, used


def process_recording(rec):
    """Generate every class-aware copy for one recording."""
    rid = rec["rec_id"]
    out = {"rec_id": rid, "aug": [], "error": None,
           "stats": collections.Counter(), "boxes": collections.Counter()}
    try:
        events = rec["_events"]
        if not events:
            return out
        raw = mne.io.read_raw_edf(rec["edf"], preload=True, verbose=False)
        names = {n.strip().upper(): n for n in raw.ch_names}
        if any(c not in names for c in B.STD_CHANNELS):
            out["error"] = "missing channels"
            return out
        raw.pick([names[c] for c in B.STD_CHANNELS])
        data = raw.get_data(units="uV")
        sfreq = float(raw.info["sfreq"])
        n_total = data.shape[1]
        win_samples = int(B.WINDOW_SEC * sfreq)
        n_win = int((n_total / sfreq) // B.WINDOW_SEC)

        min_d = int(round(MIN_SHIFT_SEC * sfreq))
        max_d = int(round(MAX_SHIFT_SEC * sfreq))

        for widx in range(n_win):
            w0 = widx * B.WINDOW_SEC
            w1 = w0 + B.WINDOW_SEC
            in_win = [e for e in events
                      if e["event_start"] < w1 and e["event_end"] > w0]
            classes = {e["label"] for e in in_win}
            n_copies = copies_for(classes)
            if not n_copies:
                continue

            driving = driving_classes(classes)
            src_keep = {c: max((overlap(e, w0, w1)
                                for e in in_win if e["label"] == c), default=0.0)
                        for c in driving}

            cands = [s * d for s in (+1, -1) for d in range(min_d, max_d + 1)]
            random.Random(RANDOM_SEED * 1000003 + win_seed(rid, widx)).shuffle(cands)

            made, tried = 0, 0
            for d in cands:
                if made >= n_copies or tried >= MAX_OFFSET_TRIES:
                    break
                tried += 1
                s0 = int(w0 * sfreq) + d
                if s0 < 0 or s0 + win_samples > n_total:
                    continue
                ns = w0 + d / sfreq
                ne = ns + B.WINDOW_SEC
                ev = [e for e in events
                      if e["event_start"] < ne and e["event_end"] > ns]

                ok = True
                for c, best in src_keep.items():
                    if best <= 0:
                        continue
                    new_best = max((overlap(e, ns, ne)
                                    for e in ev if e["label"] == c), default=0.0)
                    if new_best < MIN_KEEP_FRAC * best:
                        ok = False
                        break
                if not ok:
                    out["stats"]["offset_rejected_guard"] += 1
                    continue

                lines, used = label_lines(ev, ns)
                if not lines:
                    out["stats"]["copy_lost_all_events"] += 1
                    continue

                made += 1
                stub = "%s_w%04d_ca%d" % (rid, widx, made)
                B.render_window(data[:, s0:s0 + win_samples],
                                os.path.join(B.OUT_IMAGES, stub + ".jpg"))
                with open(os.path.join(B.OUT_LABELS, stub + ".txt"), "w") as fh:
                    fh.write("\n".join(lines) + "\n")
                out["aug"].append({"stub": stub, "rec_id": rid, "src_window": widx,
                                   "mode": "shift", "shift_sec": d / sfreq,
                                   "n_boxes": len(lines)})
                out["stats"]["shifted"] += 1
                out["boxes"].update(used)

            # top up with amplitude+noise rather than under-representing a rare class
            rng = random.Random(RANDOM_SEED * 7919 + win_seed(rid, widx))
            while made < n_copies:
                s0 = int(w0 * sfreq)
                w = data[:, s0:s0 + win_samples]
                if w.shape[1] != win_samples:
                    break
                scale = rng.uniform(*AMP_SCALE_RANGE)
                noise = np.random.RandomState(
                    (win_seed(rid, widx) + made) % (2 ** 32)).normal(
                    0, NOISE_STD_FRAC * (w.std() or 1.0), w.shape)
                lines, used = label_lines(in_win, w0)
                if not lines:
                    break
                made += 1
                stub = "%s_w%04d_ca%d" % (rid, widx, made)
                B.render_window(w * scale + noise,
                                os.path.join(B.OUT_IMAGES, stub + ".jpg"))
                with open(os.path.join(B.OUT_LABELS, stub + ".txt"), "w") as fh:
                    fh.write("\n".join(lines) + "\n")
                out["aug"].append({"stub": stub, "rec_id": rid, "src_window": widx,
                                   "mode": "ampnoise", "shift_sec": 0.0,
                                   "n_boxes": len(lines)})
                out["stats"]["fallback_ampnoise"] += 1
                out["boxes"].update(used)
        del data, raw
    except Exception as e:
        out["error"] = repr(e)
    out["stats"] = dict(out["stats"])
    out["boxes"] = dict(out["boxes"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    recs = B.load_manifest_with_events()
    recs = [r for r in recs if r["_events"]]
    if args.verify:
        # prefer recordings holding the rare classes - what the guard exists for
        rare = [r for r in recs
                if {e["label"] for e in r["_events"]} & {"Polyspike", "Sharp Wave"}]
        recs = (rare[:8] + recs[:4])[:12]

    print("=" * 78)
    print("CLASS-AWARE AUGMENTATION%s" % ("  [VERIFY]" if args.verify else ""))
    print("  copies per class : %s" % COPIES_PER_CLASS)
    print("  shift range      : +-%.0f..%.0f s, without replacement"
          % (MIN_SHIFT_SEC, MAX_SHIFT_SEC))
    print("  in-frame guard   : driving class keeps >= %.0f%% of source overlap"
          % (MIN_KEEP_FRAC * 100))
    print("  recordings       : %d" % len(recs))
    print("=" * 78)

    results = []
    ctx = mp.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process_recording, recs, chunksize=2)):
            results.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(recs):
                n = sum(len(x["aug"]) for x in results)
                el = time.time() - t0
                print("  %5d/%d recordings  %7d copies  %5.1f min"
                      % (i + 1, len(recs), n, el / 60))

    aug = [a for r in results for a in r["aug"]]
    stats = collections.Counter()
    boxes = collections.Counter()
    for r in results:
        stats.update(r["stats"])
        boxes.update(r["boxes"])
    errs = [r for r in results if r["error"]]

    print("\n" + "=" * 78)
    print("AUGMENTATION COMPLETE  (%.1f min)" % ((time.time() - t0) / 60))
    print("  copies generated        : %d" % len(aug))
    print("    time-shifted          : %d" % stats["shifted"])
    print("    amplitude+noise topup : %d" % stats["fallback_ampnoise"])
    print("  offsets rejected by guard: %d" % stats["offset_rejected_guard"])
    print("  copies that lost ALL events: %d  (%s)"
          % (stats["copy_lost_all_events"],
             "GUARD OK" if stats["copy_lost_all_events"] == 0 else "rejected, not written"))
    print("  failures: %d" % len(errs))
    for e in errs[:10]:
        print("     %-24s %s" % (e["rec_id"], e["error"]))
    print("\n  boxes added by class:")
    for c in COPIES_PER_CLASS:
        print("     %-24s %8d" % (c, boxes[c]))

    if not args.verify:
        with open(OUT_INDEX, "w") as fh:
            json.dump({"copies_per_class": COPIES_PER_CLASS, "aug": aug}, fh)
        print("\nwrote %s" % OUT_INDEX)


if __name__ == "__main__":
    main()
