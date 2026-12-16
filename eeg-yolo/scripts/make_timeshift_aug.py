"""
TIME-SHIFT AUGMENTATION FOR ABNORMAL WINDOWS  (replaces amplitude+noise copies)
==============================================================================
WHY
---
The existing augmented copies (`window_aug*.jpg`) differ from their source only
by +-15% per-channel amplitude scaling and 3% Gaussian noise. After the
1280 -> 640 downscale the model sees a near-identical picture, so each abnormal
window is effectively presented 3x. That drives memorisation: across every run
so far the model peaks around epoch 10-14 and then validation box loss RISES
while training loss keeps falling.

WHAT THIS DOES
--------------
Generates the same number of copies, but each one is a genuinely different
10-second window: the signal is re-cut from the source recording at a random
offset of +-1 to 2 seconds, and every bounding box moves with it.

The neighbouring windows needed for that re-cut are already in X_windows.pkl for
~90% of abnormal windows (measured: 75.6% have the next window, 75.6% the
previous, 89.6% at least one), so no EDF re-read is required. The remaining
~10% fall back to the old amplitude+noise method rather than being dropped.

CORRECTNESS NOTES (the two things that are easy to get wrong here)
-----------------------------------------------------------------
1. Shifting the window pulls in signal from a NEIGHBOURING window, which may
   carry its own events. Those must be labelled too - an unlabelled real event
   in the frame actively teaches the model to suppress true positives. So the
   event list for a shifted window is the UNION of the events of the source and
   its neighbours, re-filtered to whatever overlaps the new time span.
2. Boxes are never shifted by hand. The new annotation stores the new absolute
   `window_start`, and the existing label writer in visualization2.py derives
   box geometry from `event_start - window_start`. That means the shifted boxes
   go through the exact same code path as the originals, and events that slide
   out of frame are dropped by the same `end_t <= start_t` guard.

Rendering is done by importing visualization2 and calling ITS render function,
so DPI, channel spacing, amplitude scale and JPEG quality cannot drift from the
images the model already trains on.

OUTPUT
------
  eeg_images/window_shift{src:06d}_{k}.jpg
  yolo_labels/window_shift{src:06d}_{k}.txt
  eeg_data/active_indices_v4.pkl   (originals + shift ids, no `aug` ids)
  debug_timeshift/                 (visual verification renders)

Nothing existing is overwritten - the `aug*` files stay untouched, so the
current best run (strongaug_640) remains exactly reproducible.

Usage:
    python make_timeshift_aug.py --verify     # 24 debug renders, no bulk work
    python make_timeshift_aug.py              # full generation
"""

import os
import sys
import time
import pickle
import random
import argparse
import numpy as np
from collections import Counter
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# Import Part 2 and reuse its render path verbatim.
import visualization2 as v2

# =========================
# CONFIGURATION
# =========================

DATA_DIR = "eeg_data"
OUT_DEBUG = "debug_timeshift"

COPIES_PER_ABNORMAL = 2          # match the existing AUGS_PER_ABNORMAL

MIN_SHIFT_SEC = 1.0
MAX_SHIFT_SEC = 2.0

RANDOM_SEED = 42

ACTIVE_OUT = os.path.join(DATA_DIR, "active_indices_v4.pkl")

rng = random.Random(RANDOM_SEED)
np_rng = np.random.default_rng(RANDOM_SEED)


# =========================
# NEIGHBOUR INDEX
# =========================

def build_neighbour_index(annotations):
    """(file, window_idx) -> position in the kept-window list."""
    return {(a["file"], a["window_idx"]): i for i, a in enumerate(annotations)}


def _dedupe_events(events):
    """Part 1 assigns an event to EVERY window it overlaps, so the same event
    appears in both a window and its neighbour. Collapse those."""
    seen = set()
    out = []
    for e in events:
        key = (e["label"], round(e["event_start"], 4),
               round(e["event_end"], 4), e.get("channel"))
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(e))
    return out


# =========================
# SHIFTED WINDOW CONSTRUCTION
# =========================

def plan_shift(src, annotations, nb_index):
    """Work out what signal is available around window `src`.

    Returns (buf_parts, base_offset_samples, d_min, d_max, pooled_events) where
    buf_parts are the window indices to concatenate in order, base_offset is
    where the source window starts inside that concatenation, and d_min/d_max
    are the feasible shift bounds in SAMPLES. Returns None if the source window
    is unusable."""
    ann = annotations[src]
    key_prev = (ann["file"], ann["window_idx"] - 1)
    key_next = (ann["file"], ann["window_idx"] + 1)

    prev = nb_index.get(key_prev)
    nxt = nb_index.get(key_next)

    parts = []
    pooled = list(ann["events"])
    base_offset = 0

    if prev is not None:
        parts.append(prev)
        pooled += annotations[prev]["events"]
    parts.append(src)
    if nxt is not None:
        parts.append(nxt)
        pooled += annotations[nxt]["events"]

    return parts, prev is not None, nxt is not None, _dedupe_events(pooled)


def make_shifted(src, k, annotations, X, nb_index, stats):
    """Build one time-shifted copy of window `src`.

    Returns (window_array, new_annotation, mode) where mode is 'shift' or
    'fallback'. Never returns None - falls back to amplitude+noise when the
    source has no usable neighbour."""
    ann = annotations[src]
    sfreq = float(ann["sfreq"])
    win = X[src]
    n_samples = win.shape[1]

    parts, has_prev, has_next, pooled = plan_shift(src, annotations, nb_index)

    min_d = int(round(MIN_SHIFT_SEC * sfreq))
    max_d = int(round(MAX_SHIFT_SEC * sfreq))

    # Which directions can we actually shift?
    #   +d needs signal AFTER the window  -> requires the NEXT window
    #   -d needs signal BEFORE the window -> requires the PREVIOUS window
    directions = []
    if has_next:
        directions.append(+1)
    if has_prev:
        directions.append(-1)

    if not directions:
        # ~10% of abnormal windows: keep the old behaviour rather than drop.
        stats["fallback"] += 1
        w = v2._augment_window(win)
        new_ann = dict(ann)
        new_ann["events"] = [dict(e) for e in ann["events"]]
        return w, new_ann, "fallback"

    # Alternate direction between the k copies when both are available, so the
    # two copies of a window are not shifted the same way.
    if len(directions) == 2:
        sign = directions[(k - 1) % 2]
    else:
        sign = directions[0]

    d = sign * rng.randint(min_d, max_d)

    # Concatenate only what we need, and track where the source window starts.
    arrays = [X[p] for p in parts]
    shapes = {a.shape[0] for a in arrays}
    if len(shapes) != 1:
        # Different channel counts within one file should be impossible, but
        # if it happens, fall back rather than build a corrupt image.
        stats["shape_mismatch"] += 1
        w = v2._augment_window(win)
        new_ann = dict(ann)
        new_ann["events"] = [dict(e) for e in ann["events"]]
        return w, new_ann, "fallback"

    buf = np.concatenate(arrays, axis=1)
    base_offset = X[parts[0]].shape[1] if has_prev else 0

    start = base_offset + d
    if start < 0 or start + n_samples > buf.shape[1]:
        stats["out_of_range"] += 1
        w = v2._augment_window(win)
        new_ann = dict(ann)
        new_ann["events"] = [dict(e) for e in ann["events"]]
        return w, new_ann, "fallback"

    shifted = buf[:, start:start + n_samples]

    new_start = ann["window_start"] + d / sfreq
    new_end = new_start + v2.WINDOW_SEC

    # Re-filter the pooled events to whatever overlaps the NEW span. Boxes are
    # not moved by hand - the label writer derives them from window_start.
    events = [e for e in pooled
              if e["event_start"] < new_end and e["event_end"] > new_start]

    if not events:
        # Shifted entirely off every event -> becomes a background image.
        # Legitimate, but track it: too many would dilute the abnormal set.
        stats["became_background"] += 1
        events = [{
            "label": "Normal",
            "event_start": new_start,
            "event_end": new_end,
            "channel": "All",
        }]

    new_ann = dict(ann)
    new_ann["window_start"] = new_start
    new_ann["window_end"] = new_end
    new_ann["events"] = events
    new_ann["shift_sec"] = d / sfreq
    new_ann["shift_source"] = src

    stats["shifted"] += 1
    stats["shift_secs"].append(d / sfreq)
    return shifted, new_ann, "shift"


# =========================
# DEBUG RENDER
# =========================

def render_debug_pair(src, shift_id, X, annotations, out_dir):
    """Render source and shifted window side by side with their boxes, so the
    geometry can be checked by eye before committing to a full run."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 10), dpi=90)

    for ax, (idx, ann, win) in zip(axes, [
        (src, annotations[src], X[src]),
        (shift_id, v2._AUG_ANN[shift_id], v2._AUG_X[shift_id]),
    ]):
        n_ch = win.shape[0]
        offset = 0.0
        for ch in range(n_ch):
            ax.plot(v2._scale_signal(win[ch]) + offset, linewidth=0.5, color="black")
            offset += v2.CHANNEL_SPACING

        y_min = -v2.CHANNEL_SPACING
        y_max = n_ch * v2.CHANNEL_SPACING

        for e in ann["events"]:
            if e["label"] == "Normal" or e["label"] not in v2._CLASS_MAP:
                continue
            s = max(0, e["event_start"] - ann["window_start"])
            t = min(v2.WINDOW_SEC, e["event_end"] - ann["window_start"])
            if t <= s:
                continue
            x0 = s * (win.shape[1] / v2.WINDOW_SEC)
            xw = (t - s) * (win.shape[1] / v2.WINDOW_SEC)

            ch_idx = v2._resolve_channel_indices(e, ann.get("channel_names", []))
            bbox = v2._channels_y_bbox(ch_idx, n_ch)
            if bbox is not None:
                yc_n, h_n = bbox
                yc_d = y_max - yc_n * (y_max - y_min)
                hd = h_n * (y_max - y_min)
                yb = yc_d - hd / 2
            else:
                yb, hd = y_min, y_max - y_min

            color = v2.COLOR_MAP.get(e["label"], "#FF0000")
            ax.add_patch(Rectangle((x0, yb), xw, hd, fill=False,
                                   edgecolor=color, linewidth=2.0))
            ax.text(x0, yb + hd + 5, f" {e['label']}", fontsize=7,
                    color=color, weight="bold")

        ax.set_xlim(0, win.shape[1])
        ax.set_ylim(-v2.CHANNEL_SPACING, offset)
        ax.axis("off")

    sh = v2._AUG_ANN[shift_id].get("shift_sec")
    axes[0].set_title(f"SOURCE  window_{src:06d}  t0={annotations[src]['window_start']:.2f}s",
                      fontsize=11, weight="bold")
    axes[1].set_title(
        f"SHIFTED {shift_id}  shift={sh:+.2f}s" if sh is not None
        else f"FALLBACK (amp+noise) {shift_id}", fontsize=11, weight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"pair_{src:06d}_{shift_id}.jpg"),
                dpi=90, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


# =========================
# MAIN
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="render 24 debug pairs and exit, no bulk generation")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 74)
    print("TIME-SHIFT AUGMENTATION" + ("  [VERIFY MODE]" if args.verify else ""))
    print("=" * 74)

    print("Loading Part 1 data (X_windows.pkl is ~6 GB, this takes a minute)...")
    X, annotations, class_map = v2.load_all()
    v2._W["X"], v2._W["ann"] = X, annotations
    print(f"  {len(X)} windows, {len(class_map)} classes")

    nb_index = build_neighbour_index(annotations)

    abnormal = [i for i, a in enumerate(annotations)
                if any(e["label"] != "Normal" for e in a["events"])]
    print(f"  {len(abnormal)} abnormal windows to augment "
          f"x{COPIES_PER_ABNORMAL} = {len(abnormal) * COPIES_PER_ABNORMAL} copies")

    stats = Counter()
    stats["shift_secs"] = []

    targets = abnormal[:12] if args.verify else abnormal

    # ---- build shifted windows + annotations ----
    print("\nBuilding shifted windows...")
    shift_ids = []
    for src in tqdm(targets, desc="shifting"):
        for k in range(1, COPIES_PER_ABNORMAL + 1):
            sid = f"shift{src:06d}_{k}"
            w, a, mode = make_shifted(src, k, annotations, X, nb_index, stats)
            v2._AUG_X[sid] = w
            v2._AUG_ANN[sid] = a
            shift_ids.append(sid)

    secs = stats.pop("shift_secs")
    print(f"\n  time-shifted      : {stats['shifted']}")
    print(f"  fallback (no nbr) : {stats['fallback']}")
    print(f"  out of range      : {stats['out_of_range']}")
    print(f"  shape mismatch    : {stats['shape_mismatch']}")
    print(f"  became background : {stats['became_background']} "
          f"(shifted off all events)")
    if secs:
        a = np.abs(secs)
        print(f"  |shift| sec       : min {a.min():.2f} "
              f"med {np.median(a):.2f} max {a.max():.2f}")

    # ---- verify mode: debug pairs then stop ----
    if args.verify:
        os.makedirs(OUT_DEBUG, exist_ok=True)
        print(f"\nRendering {len(shift_ids)} debug pairs to {OUT_DEBUG}/ ...")
        for sid in tqdm(shift_ids, desc="debug"):
            render_debug_pair(v2._AUG_ANN[sid].get("shift_source",
                                                   int(sid[5:11])),
                              sid, X, annotations, OUT_DEBUG)
        print(f"\nDone in {time.time() - t0:.1f}s. Inspect {OUT_DEBUG}/ "
              f"then re-run without --verify.")
        return

    # ---- render ----
    os.makedirs(v2.OUT_IMAGES, exist_ok=True)
    os.makedirs(v2.OUT_LABELS, exist_ok=True)
    print(f"\nRendering {len(shift_ids)} waveform images...")
    for sid in tqdm(shift_ids, desc="render"):
        v2.render_waveform(sid)
        # Free the array as soon as it is on disk - holding all 9,290 shifted
        # windows would be ~3 GB of float64 on top of the 6 GB source.
        del v2._AUG_X[sid]

    # ---- labels (same writer as Part 2) ----
    v2.generate_yolo_labels(class_map, shift_ids)

    # ---- active indices for the v4 dataset ----
    # Originals + shift copies. Deliberately EXCLUDES the old `aug` ids so this
    # is a clean swap of augmentation method at equal dataset size.
    active_v4 = list(range(len(annotations))) + shift_ids
    with open(ACTIVE_OUT, "wb") as f:
        pickle.dump(active_v4, f)
    print(f"\nSaved {len(active_v4)} ids to {ACTIVE_OUT}")

    # ---- shifted annotations, needed by datasetPrep for stats/stratification ----
    with open(os.path.join(DATA_DIR, "shift_annotations.pkl"), "wb") as f:
        pickle.dump({k: v2._AUG_ANN[k] for k in shift_ids}, f)
    print(f"Saved shifted annotations to {DATA_DIR}/shift_annotations.pkl")

    print(f"\nComplete in {(time.time() - t0)/60:.1f} min")


if __name__ == "__main__":
    main()
