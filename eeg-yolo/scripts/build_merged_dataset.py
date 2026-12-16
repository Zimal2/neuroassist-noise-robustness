"""
MERGED DATASET BUILDER  -  streaming render, no X_windows.pkl
=============================================================
Replaces loadWindows.py + visualization2.py + render_v6.py for the merged
corpus. The old flow held every window in RAM and pickled 6 GB of float64; at
5,456 recordings that would be ~30 GB, so windows are now rendered straight to
disk one recording at a time and never accumulated.

Geometry is IDENTICAL to the v6 render that produced the current baseline:
  CHANNEL_SPACING 270, AMPLITUDE_SCALE 70, CHANNEL_BOX_PAD_FACTOR 1.15,
  6-colour channel cycle, linewidth 0.8, JPEG quality 85, 10 s windows.

Only two things change, both deliberate:
  * DPI 200 -> 100, i.e. 640x640 instead of 1280x1280. Training runs at
    imgsz=640, so Ultralytics was downscaling every image anyway. linewidth
    0.8pt is 2.22 px at DPI 200 (-> 1.11 px after the downscale) and 1.11 px at
    DPI 100, so the model sees the same picture for a quarter of the disk.
  * All recordings are reduced to the SAME 21 channels in the same order
    (ECG / STATUS dropped). Box y-geometry is a function of the row index, so
    a 22-channel NMT-4K file and a 21-channel old file must not be laid out
    differently. All 5,456 recordings contain these 21.

Image / label naming is content-addressed (<rec_id>_w<window_idx>) rather than
a global counter, so the build is parallel-safe, resumable and diffable.

Usage:
    python3 build_merged_dataset.py --dry-run     # 20 recordings, verify only
    python3 build_merged_dataset.py               # full build
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
import sys
import json
import time
import math
import random
import argparse
import hashlib
import collections
import multiprocessing as mp

import numpy as np
import mne

mne.set_log_level("ERROR")

# --------------------------------------------------------------------- config
MANIFEST = "eeg_data/merged_manifest.json"
# 4-second build writes alongside the 10 s one; nothing existing is overwritten.
OUT_IMAGES = "eeg_images_merged4s"
OUT_LABELS = "yolo_labels_merged4s"
OUT_ANN = "eeg_data/merged_annotations4s.json"
OUT_REPORT = "eeg_data/merged_build4s_report.json"

# 10 s put the median 1.7 s event at 17% of image width (~110 px at 640) - small
# -object territory, which is where the detector was weakest. At 4 s the median
# event is 43% of the width. Measured over 63,858 events: p50 1.7 s, 77% under
# 4 s. See the duration audit in the 2026-08-15 session.
WINDOW_SEC = 4.0
TARGET_SFREQ = 200.0              # corpus majority; 55 recs (1.0%) are 100 Hz
NORMAL_KEEP_RATIO = 0.10          # matches the old pipeline's ratio
RANDOM_SEED = 42

# --- render style: must match render_v6.py -----------------------------------
FIG_SIZE = (6.4, 6.4)
DPI = 100                          # 640 px (v6 used 200 -> 1280, downscaled to 640)
CHANNEL_SPACING = 270
AMPLITUDE_SCALE = 70
LINEWIDTH = 0.8
JPEG_QUALITY = 85
CHANNEL_COLORS = ["#000000", "#D62728", "#1F77B4", "#2CA02C", "#9467BD", "#FF7F0E"]

# --- label geometry: must match visualization2.py ----------------------------
CHANNEL_BOX_PAD_FACTOR = 1.15
MIN_BOX_SEC = 0.01

# --- v2 render (2026-09-01) --------------------------------------------------
# JOINT_SCALING=False reproduces the original build exactly. See --v2.
JOINT_SCALING = False
# ABSOLUTE AMPLITUDE (--absamp, 2026-12-02). Per-window per-channel z-scoring draws
# every trace at the same height, erasing amplitude: Low Voltage (49.5% of its
# misses never proposed) is DEFINED by low amplitude. Recording-level scaling was
# tried on paper and rejected: LV covers a median 75% of its recording, so it would
# normalise LV away too. --absamp draws every channel of every recording with ONE
# fixed divisor (ABS_SD, the corpus-typical channel-window std; LV recordings sit at
# ~0.5x, consistent across all 13 sites), like a fixed clinical sensitivity (uV/mm).
# Traces are clipped at +-RECNORM_CLIP px so an artefact cannot paint the whole page.
RECNORM = False
ABS_SD = 0.12
RECNORM_CLIP = 1.5 * 270

STD_CHANNELS = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
                "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "PZ", "CZ", "A1", "A2"]

# --- bipolar render (2026-09-24) ----------------------------------------------
# Longitudinal bipolar ("double banana"), in the conventional top-to-bottom
# reading order: left temporal, left parasagittal, midline, right parasagittal,
# right temporal. Row 0 is drawn at the BOTTOM of the image (see render_window),
# so the list is reversed when drawn to put FP1-F7 at the top as a clinician
# expects. BIPOLAR=False reproduces the referential build exactly. See --bipolar.
BIPOLAR = False
BIPOLAR_CHAIN = [("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
                 ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
                 ("FZ", "CZ"), ("CZ", "PZ"),
                 ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
                 ("FP2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2")]
BIPOLAR_ROWS = BIPOLAR_CHAIN[::-1]      # draw order, bottom row first
# Which module parses the CSVs. The bipolar build pins the pre-fix parser so the
# montage is its ONLY variable against the referential baseline.
# EEG_LABEL_PARSER (added 2026-11-25): which CSV parser to use. Default is the
# current loadWindows; set EEG_LABEL_PARSER=loadWindows_prefix_20260924 to rebuild
# the pre-2026-09-24 baseline corpus that every recorded result was trained on.
LABEL_PARSER = os.environ.get("EEG_LABEL_PARSER", "loadWindows")

# 3-CLASS GROUPING
# ----------------
# The fine-grained classes do not have the recording support to be learned
# separately. Measured on the clean corpus (clipped recordings excluded):
# Polyspike 19 recs, Spike 25, Generalized Slowing 12, Slow Wave 10, Triphasic 4,
# Burst Suppression 2, GPED 2 - all under the 30-recording threshold, and their
# fine-grained AP50s were 0.002-0.030, i.e. noise. Grouping puts every class
# comfortably above the threshold while keeping the split clinically standard.
#
# Artifacts (110 recs) is deliberately NOT a class here: it is not a clinical
# finding. Adding it as a 4th "this is a blink, not a spike" class is a separate
# experiment, not part of this build.
GROUP_OF = {
    # epileptiform (~450 recordings)
    "Spike and Wave": "Epileptiform",
    "Sharp Wave": "Epileptiform",
    "Sharp and Slow Wave": "Epileptiform",
    "Spike": "Epileptiform",
    "Polyspike": "Epileptiform",
    "Generalized Periodic Epileptiform Discharges": "Epileptiform",
    # slowing (~400 recordings)
    "Delta Slow Wave": "Slowing",
    "Theta Wave": "Slowing",
    "Delta and Theta Wave": "Slowing",
    "Generalized Slowing": "Slowing",
    "Slow Wave": "Slowing",
    # low voltage / suppressed (80 recordings)
    "Low Voltage": "Low Voltage",
}

CLASS_MAP = {"Epileptiform": 0, "Slowing": 1, "Low Voltage": 2}

# Add an extra window centred on any event that straddles a grid boundary.
# Turned off by --legacy-10s, which reproduces the grid-only 10 s build.
EVENT_CENTRED_WINDOWS = True

N_WORKERS = 8


# --------------------------------------------------------------------- helpers
def keep_normal(rec_id, widx):
    """Deterministic, parallel-safe sampling decision for a background window."""
    h = hashlib.sha256(("%s|%d|%d" % (rec_id, widx, RANDOM_SEED)).encode()).digest()
    return (int.from_bytes(h[:8], "big") / 2 ** 64) < NORMAL_KEEP_RATIO


def scale_signal(sig, sd=None):
    """Scale one channel for drawing.

    sd=None  -> per-channel z-scoring (original behaviour). Every channel is
                drawn at the same visual amplitude whatever its real amplitude.
    sd=value -> a divisor shared across the whole window, so a channel that
                genuinely stands out KEEPS its extra amplitude on the page.

    Why it matters: a focal event IS one channel standing out - measured at
    1.45x the median channel amplitude (p90 2.58x). Per-channel scaling divides
    that channel by its own elevated std and flattens it back to 1.0x, deleting
    the cue before YOLO sees it. Generalized events are unaffected either way
    (they sit at 1.05x, and all channels scale together). See PROJECT_NOTES 6.2c.
    """
    sig = sig - sig.mean()
    if sd is None:
        sd = sig.std()
    return sig * (AMPLITUDE_SCALE / sd) if sd > 0 else sig * AMPLITUDE_SCALE


def resolve_channel_indices(ch_str, channel_names):
    if not ch_str or ch_str in ("Unknown", "All"):
        return []
    upper = [n.strip().upper() for n in channel_names]
    idx = []
    for tok in str(ch_str).split():
        name = tok.split("-")[0].strip().upper()
        if name in upper:
            idx.append(upper.index(name))
    return sorted(set(idx))


def bipolar_rows_for(ch_indices, channel_names):
    """Bipolar rows that carry any annotated electrode.

    One event still yields ONE box (the min..max row span), so GT box counts
    are unchanged vs the referential build - changing them is what made the 2 s
    mAP50 incomparable (PROJECT_NOTES SS 6.2k). Cost: FP1/FP2/O1/O2 each sit in
    two chains, so a single-electrode event there spans several rows.
    """
    names = {channel_names[i].upper() for i in ch_indices}
    return [r for r, (a, b) in enumerate(BIPOLAR_ROWS) if a in names or b in names]


def channels_y_bbox(ch_indices, n_channels):
    if not ch_indices or not n_channels:
        return None
    y_min = -CHANNEL_SPACING
    y_max = n_channels * CHANNEL_SPACING
    total = y_max - y_min
    pad = CHANNEL_SPACING * CHANNEL_BOX_PAD_FACTOR / 2.0
    lo = min(ch_indices) * CHANNEL_SPACING - pad
    hi = max(ch_indices) * CHANNEL_SPACING + pad
    y_top = 1.0 - (hi - y_min) / total
    y_bot = 1.0 - (lo - y_min) / total
    y_c = (y_top + y_bot) / 2.0
    h = min(max(y_bot - y_top, 0.0), 1.0)
    half = h / 2.0
    return min(max(y_c, half), 1.0 - half), h


# Rasterising 21 x 2000-point polylines is the whole cost of the build. Reusing
# the Line2D artists instead of clear()+plot() per window is worth ~1.25x and is
# pixel-identical.
#
# Raising path.simplify_threshold to 1.0 buys another 1.22x but is NOT taken:
# at 2000 samples across 640 px (3.1 samples/pixel) it drops points within a
# pixel of the local line, which blunts exactly the narrow spike peaks this
# model exists to detect (measured mean |dpixel| 6.7, max 255 against the
# unsimplified render). Antialiasing stays ON to match the v6 baseline.
matplotlib.rcParams["path.simplify_threshold"] = 1.0 / 9.0   # matplotlib default

_FIG = {}


def get_fig(n_ch, n_samples):
    key = (n_ch, n_samples)
    if key not in _FIG:
        _FIG.clear()                       # one live figure per worker
        fig, ax = plt.subplots(figsize=FIG_SIZE, dpi=DPI)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        x = np.arange(n_samples)
        lines = [ax.plot(x, np.zeros(n_samples), linewidth=LINEWIDTH,
                         color=CHANNEL_COLORS[c % len(CHANNEL_COLORS)])[0]
                 for c in range(n_ch)]
        ax.set_xlim(0, n_samples)
        ax.set_ylim(-CHANNEL_SPACING, n_ch * CHANNEL_SPACING)
        ax.axis("off")
        _FIG[key] = (fig, ax, lines)
    return _FIG[key]


def render_window(window, path, sdvec=None):
    n_ch, n_samples = window.shape
    fig, ax, lines = get_fig(n_ch, n_samples)
    if sdvec is not None:                      # --absamp: fixed divisor per channel
        offset = 0.0
        for ch in range(n_ch):
            lines[ch].set_ydata(np.clip(scale_signal(window[ch], float(sdvec[ch])), -RECNORM_CLIP, RECNORM_CLIP) + offset)
            offset += CHANNEL_SPACING
        fig.savefig(path, dpi=DPI, format="jpg", pil_kwargs={"quality": JPEG_QUALITY, "optimize": True})
        return
    # MEDIAN of the per-channel stds, not the global std: one artefact channel
    # would otherwise compress every other trace in the window to a flat line.
    sd = float(np.median(window.std(axis=1))) if JOINT_SCALING else None
    offset = 0.0
    for ch in range(n_ch):
        lines[ch].set_ydata(scale_signal(window[ch], sd) + offset)
        offset += CHANNEL_SPACING
    fig.savefig(path, dpi=DPI, format="jpg",
                pil_kwargs={"quality": JPEG_QUALITY, "optimize": True})


# ----------------------------------------------------------------- per-record
def process_recording(rec):
    """Render + label every kept window of one recording. Returns a summary."""
    rid = rec["rec_id"]
    out = {"rec_id": rid, "windows": [], "error": None,
           "n_event_win": 0, "n_bg_win": 0, "boxes": collections.Counter(),
           "boxes_fine": collections.Counter()}
    try:
        raw = mne.io.read_raw_edf(rec["edf"], preload=True, verbose=False)
        names = {n.strip().upper(): n for n in raw.ch_names}
        missing = [c for c in STD_CHANNELS if c not in names]
        if missing:
            out["error"] = "missing channels: %s" % missing
            return out
        raw.pick([names[c] for c in STD_CHANNELS])
        # Most of the corpus is 200 Hz but ~7% of the old NMT-Events recordings
        # are 100 Hz. The time->pixel mapping is unaffected (a window is always
        # WINDOW_SEC wide edge to edge), but a spike drawn from half the samples
        # has visibly smoother texture, which is a domain shift the detector
        # would have to absorb for no reason. Resample so every image is drawn
        # from the same sample density.
        if float(raw.info["sfreq"]) != TARGET_SFREQ:
            raw.resample(TARGET_SFREQ)
        data = raw.get_data(units="uV")
        if BIPOLAR:
            pos = {c: i for i, c in enumerate(STD_CHANNELS)}
            data = np.stack([data[pos[a]] - data[pos[b]] for a, b in BIPOLAR_ROWS])
        sfreq = float(raw.info["sfreq"])
        total_sec = data.shape[1] / sfreq
        win_samples = int(WINDOW_SEC * sfreq)

        events = rec["_events"]
        n_win = int(total_sec // WINDOW_SEC)
        rec_sd = np.full(data.shape[0], ABS_SD) if RECNORM else None   # --absamp

        # Grid windows tile the recording end to end. An event that straddles a
        # grid boundary gets split into two partial boxes, so for those events
        # only, add one extra window centred on the event. Centring every event
        # would nearly double the image count to re-show the ~60% that already
        # sit whole inside one window, and it cannot help events longer than the
        # window at all - both are skipped.
        #
        # Starts are snapped to the sample grid so w0 is exactly the first
        # sample's time; otherwise int() truncation would offset the box by up
        # to 1 sample (0.8 px at 640) against the pixels actually drawn.
        plan = [(widx * WINDOW_SEC, "w%04d" % widx, widx) for widx in range(n_win)]
        seen = {int(round(w0 * sfreq)) for w0, _, _ in plan}
        max_start = total_sec - WINDOW_SEC
        for k, e in enumerate(events if EVENT_CENTRED_WINDOWS else []):
            if max_start <= 0:
                break
            if e["event_end"] - e["event_start"] >= WINDOW_SEC:
                continue                       # too long to ever fit; centring is moot
            if int(e["event_start"] // WINDOW_SEC) == int(e["event_end"] // WINDOW_SEC):
                continue                       # already whole inside one grid window
            mid = (e["event_start"] + e["event_end"]) / 2.0
            s0 = int(round(min(max(mid - WINDOW_SEC / 2.0, 0.0), max_start) * sfreq))
            if s0 in seen:
                continue
            seen.add(s0)
            plan.append((s0 / sfreq, "e%04d" % k, -1))

        for w0, tag, widx in plan:
            w1 = w0 + WINDOW_SEC
            in_win = [e for e in events
                      if e["event_start"] < w1 and e["event_end"] > w0]
            # widx < 0 marks an event-centred window, which always has an event.
            if not in_win and not keep_normal(rid, widx):
                continue

            s0 = int(round(w0 * sfreq))
            win = data[:, s0:s0 + win_samples]
            if win.shape[1] != win_samples:
                continue

            stub = "%s_%s" % (rid, tag)
            lines = []
            for e in in_win:
                st = max(0.0, e["event_start"] - w0)
                en = min(WINDOW_SEC, e["event_end"] - w0)
                if en - st < MIN_BOX_SEC:
                    continue
                cid = CLASS_MAP[e["group"]]
                xc = min(max(((st + en) / 2) / WINDOW_SEC, 0.0), 1.0)
                wd = min(max((en - st) / WINDOW_SEC, 0.0), 1.0)
                ch_idx = resolve_channel_indices(e.get("channel"), STD_CHANNELS)
                if BIPOLAR:
                    bbox = channels_y_bbox(bipolar_rows_for(ch_idx, STD_CHANNELS),
                                           len(BIPOLAR_ROWS))
                else:
                    bbox = channels_y_bbox(ch_idx, len(STD_CHANNELS))
                yc, ht = bbox if bbox else (0.5, 1.0)
                lines.append("%d %.6f %.6f %.6f %.6f" % (cid, xc, yc, wd, ht))
                out["boxes"][e["group"]] += 1
                out["boxes_fine"][e["label"]] += 1

            render_window(win, os.path.join(OUT_IMAGES, stub + ".jpg"), sdvec=rec_sd)
            with open(os.path.join(OUT_LABELS, stub + ".txt"), "w") as fh:
                fh.write("\n".join(lines))
                if lines:
                    fh.write("\n")

            out["windows"].append({"stub": stub, "rec_id": rid, "window_idx": widx,
                                   "t0": round(w0, 4),
                                   "event_centred": widx < 0,
                                   "n_boxes": len(lines),
                                   "classes": sorted({l.split()[0] for l in lines})})
            if lines:
                out["n_event_win"] += 1
            else:
                out["n_bg_win"] += 1
        del data, raw
    except Exception as e:
        out["error"] = repr(e)
    out["boxes"] = dict(out["boxes"])
    out["boxes_fine"] = dict(out["boxes_fine"])
    return out


# --------------------------------------------------------------------- driver
def load_manifest_with_events(limit=None):
    import importlib
    LW = importlib.import_module(LABEL_PARSER)
    print("label parser: %s" % LW.__file__)
    with open(MANIFEST) as fh:
        man = json.load(fh)
    recs = man["recordings"]
    if limit:
        # a mix of annotated and background recordings
        ann = [r for r in recs if r["csv"]][:limit // 2]
        bg = [r for r in recs if not r["csv"]][:limit // 2]
        recs = ann + bg
    print("parsing annotations for %d recordings..." % len(recs))
    for r in recs:
        evs = []
        if r["csv"]:
            try:
                _, parsed = LW.parse_csv_events(r["csv"])
                evs = [{"label": e["label"], "group": GROUP_OF[e["label"]],
                        "event_start": e["event_start"],
                        "event_end": e["event_end"], "channel": e["channel"]}
                       for e in parsed if e["label"] in GROUP_OF]
            except Exception as e:
                print("  ! csv parse failed %s: %s" % (r["rec_id"], e))
        r["_events"] = evs
    return recs


def main():
    # One declaration for both --v2 and --legacy-10s. Workers are forked after
    # this point, so rebinding here is enough - each child inherits the config.
    global JOINT_SCALING, STD_CHANNELS, WINDOW_SEC, EVENT_CENTRED_WINDOWS
    global BIPOLAR, LABEL_PARSER, RECNORM
    global OUT_IMAGES, OUT_LABELS, OUT_ANN, OUT_REPORT, CLASS_MAP, GROUP_OF

    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="build 20 recordings only, then report")
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--legacy-10s", action="store_true", dest="legacy10s",
                    help="rebuild the superseded 10 s / 5-class corpus "
                         "(eeg_images_merged), whose images were deleted to "
                         "make room for the 4 s build. Restores the window "
                         "length, the 5 fine classes, the old output paths, "
                         "and the no-event-centred-windows behaviour.")
    ap.add_argument("--two-sec", action="store_true", dest="two_sec",
                    help="2-second windows. Leednet reports 2 s optimal and "
                         "NeuroAssist uses it; we tested 10s->4s but never "
                         "4s->2s. Event-centred windows stay ON, which is the "
                         "same fix 50%% overlap would provide at half the cost "
                         "and without changing a second variable.")
    ap.add_argument("--v3", action="store_true",
                    help="A1/A2 dropped ONLY - per-channel scaling kept. "
                         "De-confounds --v2, which bundled that with joint "
                         "amplitude scaling.")
    ap.add_argument("--absamp", action="store_true",
                    help="absolute amplitude: one fixed divisor for all channels/recordings -> eeg_images_merged4s_abs")
    ap.add_argument("--v2", action="store_true",
                    help="v2 render: joint amplitude scaling (preserves the "
                         "focal amplitude cue) and A1/A2 dropped (never "
                         "annotated in any of 1,278 CSVs, yet they occupied "
                         "9.5%% of every image). Writes to *_v2 paths so the "
                         "original corpus is untouched.")
    ap.add_argument("--bipolar", action="store_true",
                    help="longitudinal bipolar (double banana) montage, 18 "
                         "derivations from the 19 scalp electrodes. Per-channel "
                         "scaling and every other render setting unchanged, "
                         "and labels parsed with the frozen pre-2026-09-24 "
                         "parser, so the montage is the only variable vs "
                         "merged4s. Writes to *_bipolar paths.")
    args = ap.parse_args()

    if args.bipolar:
        # Clinicians localise spikes by the phase reversal a bipolar chain
        # shows; the referential montage hides it (PROJECT_NOTES SS 11 item 3,
        # never tried). A1/A2 are references, never annotated, and are not part
        # of the chain.
        BIPOLAR = True
        LABEL_PARSER = "loadWindows_prefix_20260924"
        STD_CHANNELS = [c for c in STD_CHANNELS if c not in ("A1", "A2")]
        OUT_IMAGES = "eeg_images_merged4s_bipolar"
        OUT_LABELS = "yolo_labels_merged4s_bipolar"
        OUT_ANN = "eeg_data/merged_annotations4s_bipolar.json"
        OUT_REPORT = "eeg_data/merged_build4s_bipolar_report.json"
        print("[--bipolar] %d bipolar derivations from %d electrodes -> %s"
              % (len(BIPOLAR_ROWS), len(STD_CHANNELS), OUT_IMAGES))

    if getattr(args, "two_sec", False):
        # Only WINDOW_SEC changes. Same render, same channels, same classes,
        # same clean exclusion list, same fold assignment (folds are per
        # RECORDING, so merged_folds4s_clean.json applies unchanged) - so the
        # comparison against the 4 s corpus is single-variable.
        WINDOW_SEC = 2.0
        OUT_IMAGES = "eeg_images_merged2s"
        OUT_LABELS = "yolo_labels_merged2s"
        OUT_ANN = "eeg_data/merged_annotations2s.json"
        OUT_REPORT = "eeg_data/merged_build2s_report.json"
        print("[--two-sec] WINDOW_SEC=2.0, event-centred windows ON -> %s"
              % OUT_IMAGES)

    ap_v3 = getattr(args, "v3", False)
    if ap_v3:
        # DE-CONFOUNDER for --v2. v2 bundled two changes and gained +0.016 mAP50
        # while focal recall moved -0.009, i.e. the amplitude hypothesis failed.
        # v3 keeps ONLY the A1/A2 removal, with the original per-channel scaling.
        # If v3 ~= v2 (0.424), joint scaling contributed nothing and should go.
        STD_CHANNELS = [c for c in STD_CHANNELS if c not in ("A1", "A2")]
        OUT_IMAGES = "eeg_images_merged4s_v3"
        OUT_LABELS = "yolo_labels_merged4s_v3"
        OUT_ANN = "eeg_data/merged_annotations4s_v3.json"
        OUT_REPORT = "eeg_data/merged_build4s_v3_report.json"
        print("[--v3] per-channel scaling (unchanged), %d channels (A1/A2 dropped)"
              % len(STD_CHANNELS))
        print("[--v3] -> %s" % OUT_IMAGES)

    if args.absamp:
        RECNORM = True
        OUT_IMAGES = "eeg_images_merged4s_abs"
        OUT_LABELS = "yolo_labels_merged4s_abs"
        OUT_ANN = "eeg_data/merged_annotations4s_abs.json"
        OUT_REPORT = "eeg_data/merged_build4s_abs_report.json"
        print("[--absamp] absolute amplitude, divisor %.3f -> %s" % (ABS_SD, OUT_IMAGES))

    if args.v2:
        JOINT_SCALING = True
        # A1/A2 are reference electrodes, named in 0 of ~1,164,000 annotation
        # rows. Every recording carries them (0 build failures), so dropping
        # them changes the layout only - not which recordings are included.
        STD_CHANNELS = [c for c in STD_CHANNELS if c not in ("A1", "A2")]
        OUT_IMAGES = "eeg_images_merged4s_v2"
        OUT_LABELS = "yolo_labels_merged4s_v2"
        OUT_ANN = "eeg_data/merged_annotations4s_v2.json"
        OUT_REPORT = "eeg_data/merged_build4s_v2_report.json"
        print("[--v2] joint amplitude scaling ON, %d channels (A1/A2 dropped)"
              % len(STD_CHANNELS))
        print("[--v2] -> %s" % OUT_IMAGES)

    if args.legacy10s:
        WINDOW_SEC = 10.0
        EVENT_CENTRED_WINDOWS = False    # the 10 s build had grid windows only
        OUT_IMAGES = "eeg_images_merged"
        OUT_LABELS = "yolo_labels_merged"
        OUT_ANN = "eeg_data/merged_annotations.json"
        OUT_REPORT = "eeg_data/merged_build_report.json"
        CLASS_MAP = {"Delta Slow Wave": 0, "Polyspike": 1, "Sharp Wave": 2,
                     "Sharp and Slow Wave": 3, "Spike and Wave": 4}
        GROUP_OF = {c: c for c in CLASS_MAP}
        print("[--legacy-10s] 10 s windows, 5 fine classes -> %s" % OUT_IMAGES)
        print("NOTE: the clock and label fixes of 2026-08-15 still apply, so "
              "this is NOT byte-identical to the pre-fix build.")

    t0 = time.time()
    os.makedirs(OUT_IMAGES, exist_ok=True)
    os.makedirs(OUT_LABELS, exist_ok=True)

    recs = load_manifest_with_events(limit=20 if args.dry_run else None)
    print("=" * 74)
    print("BUILD MERGED DATASET%s" % ("  [DRY RUN]" if args.dry_run else ""))
    print("  recordings      : %d" % len(recs))
    print("  render          : %dx%d px, quality %d"
          % (FIG_SIZE[0] * DPI, FIG_SIZE[1] * DPI, JPEG_QUALITY))
    print("  channels        : %d (ECG/STATUS dropped)%s"
          % (len(STD_CHANNELS), "  -> %d bipolar rows" % len(BIPOLAR_ROWS)
             if BIPOLAR else ""))
    print("  NORMAL_KEEP_RATIO %.2f" % NORMAL_KEEP_RATIO)
    print("=" * 74)

    results = []
    ctx = mp.get_context("fork")
    # maxtasksperchild: recycle workers periodically. The v3 render deadlocked
    # at 5,400/5,456 recordings with every worker in futex_do_wait and one
    # replacement worker present - i.e. a worker died and imap_unordered hung
    # on its orphaned chunk. Each worker also caches matplotlib figures in the
    # _FIG global, which grows for the life of the process. Recycling bounds
    # both. Output is unaffected.
    with ctx.Pool(args.workers, maxtasksperchild=200) as pool:
        for i, r in enumerate(pool.imap_unordered(process_recording, recs, chunksize=4)):
            results.append(r)
            if (i + 1) % 200 == 0 or i + 1 == len(recs):
                done = sum(len(x["windows"]) for x in results)
                el = time.time() - t0
                print("  %5d/%d recordings  %7d windows  %5.1f min  (%.0f win/s)"
                      % (i + 1, len(recs), done, el / 60, done / max(el, 1)))

    errs = [r for r in results if r["error"]]
    wins = [w for r in results for w in r["windows"]]
    boxes = collections.Counter()
    boxes_fine = collections.Counter()
    for r in results:
        boxes.update(r["boxes"])
        boxes_fine.update(r["boxes_fine"])
    n_ev = sum(r["n_event_win"] for r in results)
    n_bg = sum(r["n_bg_win"] for r in results)
    n_centred = sum(1 for w in wins if w["event_centred"])

    print("\n" + "=" * 74)
    print("BUILD COMPLETE  (%.1f min)" % ((time.time() - t0) / 60))
    print("  recordings processed : %d   failed: %d" % (len(results), len(errs)))
    print("  windows written      : %d" % len(wins))
    print("     with >=1 box      : %d" % n_ev)
    print("     background        : %d" % n_bg)
    print("     event-centred     : %d" % n_centred)
    print("  boxes by class:")
    for c in CLASS_MAP:
        print("     %-24s %8d" % (c, boxes[c]))
    print("  total boxes          : %d" % sum(boxes.values()))
    print("  boxes by source label (the grouping, for the secondary table):")
    for c, n in boxes_fine.most_common():
        print("     %-46s %8d  -> %s" % (c, n, GROUP_OF[c]))
    if errs:
        print("\n  FAILURES (%d):" % len(errs))
        for e in errs[:15]:
            print("     %-24s %s" % (e["rec_id"], e["error"]))

    with open(OUT_ANN, "w") as fh:
        json.dump({"class_map": CLASS_MAP, "group_of": GROUP_OF,
                   "window_sec": WINDOW_SEC,
                   "channels": (["%s-%s" % p for p in BIPOLAR_ROWS] if BIPOLAR
                                else STD_CHANNELS),
                   "windows": wins}, fh)
    with open(OUT_REPORT, "w") as fh:
        json.dump({"n_recordings": len(results), "n_failed": len(errs),
                   "failures": [(e["rec_id"], e["error"]) for e in errs],
                   "n_windows": len(wins), "n_event_windows": n_ev,
                   "n_bg_windows": n_bg, "n_event_centred": n_centred,
                   "boxes": dict(boxes), "boxes_fine": dict(boxes_fine),
                   "group_of": GROUP_OF, "window_sec": WINDOW_SEC,
                   "normal_keep_ratio": NORMAL_KEEP_RATIO,
                   "render": {"px": FIG_SIZE[0] * DPI, "quality": JPEG_QUALITY},
                   "per_rec": {r["rec_id"]: len(r["windows"]) for r in results}},
                  fh, indent=1)
    print("\nwrote %s and %s" % (OUT_ANN, OUT_REPORT))


if __name__ == "__main__":
    main()
