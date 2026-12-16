"""
RE-RENDER THE WAVEFORM IMAGES: NON-OVERLAPPING TRACES + PER-CHANNEL COLOUR
=========================================================================
WHY
---
Every experiment so far changed how the model STUDIES the image (more copies,
different copies, bigger images, bigger model) and they have all plateaued at
test mAP50 0.393-0.399. Nothing has changed the image itself.

The image is the problem. With AMPLITUDE_SCALE=150 and CHANNEL_SPACING=270 at
1280 px:

    row spacing        = 58.2 px
    1 sigma excursion  = 32.3 px      -> traces overlap beyond 0.9 sigma

So adjacent channels physically cross each other most of the time, and an event
on one channel gets tangled with its neighbours. This script fixes that.

WHAT CHANGES
------------
  1. AMPLITUDE_SCALE 150 -> 70. Traces now only overlap beyond ~1.9 sigma, so
     each channel mostly stays in its own lane. This is a PLOTTING change - the
     signal is untouched, just drawn at a smaller scale (equivalent to zooming
     out). It does not conflict with the "keep the signal raw" constraint: no
     filtering, no notch, no montage.
  2. Six-colour cycle instead of all-black, so two ADJACENT channels are never
     the same colour and can be told apart where they do cross. A small cycle
     beats 21 unique hues, which would be nearly indistinguishable.
     (Safe because the training preset has hsv_h=0 and hsv_s=0, so Ultralytics
     will not jitter these colours away.)

WHAT DOES NOT CHANGE
--------------------
DPI, figure size, channel spacing, line width, xlim/ylim, JPEG quality - and
crucially the LABELS. Box geometry depends on CHANNEL_SPACING and
CHANNEL_BOX_PAD_FACTOR, neither of which moves, so yolo_labels/ is reused
as-is. That keeps this a single-variable ablation: only the picture changes.

(The box is now generously larger than the trace it marks rather than snug
against it. That is deliberate - shrinking the boxes to match would make the
targets smaller AND change the labels, confounding the experiment.)

The augmented copies are reproduced EXACTLY by replaying visualization2's
seeded RNG in the same order, so the aug images differ from the originals only
by the render style.

OUTPUT: eeg_images_v6/  (originals + aug copies, 27,483 images)
        Existing eeg_images/ is untouched.

Usage:
    python render_v6.py --preview     # 6 side-by-side comparisons, then stop
    python render_v6.py               # full render, 8 parallel workers
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os
import sys
import time
import pickle
import argparse
import numpy as np
import multiprocessing as mp
from tqdm import tqdm

import visualization2 as v2

# =========================
# NEW RENDER STYLE
# =========================

OUT_IMAGES = "eeg_images_v6"
OUT_PREVIEW = "preview_v6"

# 150 -> traces overlap beyond 0.9 sigma. 70 -> beyond ~1.9 sigma.
AMPLITUDE_SCALE = 70

# Adjacent channels always differ. Cycling 6 distinct colours beats 21 unique
# hues, which would be too similar to help.
CHANNEL_COLORS = [
    "#000000",  # black
    "#D62728",  # red
    "#1F77B4",  # blue
    "#2CA02C",  # green
    "#9467BD",  # purple
    "#FF7F0E",  # orange
]

# Everything below must match visualization2 exactly.
DPI = v2.DPI
WINDOW_SIZE = v2.WINDOW_SIZE
CHANNEL_SPACING = v2.CHANNEL_SPACING
IMG_FORMAT = v2.IMG_FORMAT
JPEG_QUALITY = v2.JPEG_QUALITY
LINEWIDTH = 0.8

N_WORKERS = 8            # physical cores; matplotlib is CPU-bound

_FIG = {}                # per-process figure cache


def _scale_signal(sig):
    """Same as visualization2._scale_signal but with the new amplitude."""
    sig = sig - sig.mean()
    std = sig.std()
    return sig * (AMPLITUDE_SCALE / std) if std > 0 else sig * AMPLITUDE_SCALE


def _fig():
    if "f" not in _FIG:
        fig, ax = plt.subplots(figsize=WINDOW_SIZE, dpi=DPI)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        _FIG["f"] = (fig, ax)
    return _FIG["f"]


def render_one(idx):
    """Render a single window with the new style. Runs inside a worker."""
    window = _DATA["get"](idx)
    fig, ax = _fig()
    ax.clear()
    offset = 0.0
    for ch in range(window.shape[0]):
        ax.plot(_scale_signal(window[ch]) + offset,
                linewidth=LINEWIDTH,
                color=CHANNEL_COLORS[ch % len(CHANNEL_COLORS)])
        offset += CHANNEL_SPACING
    ax.set_xlim(0, window.shape[1])
    ax.set_ylim(-CHANNEL_SPACING, offset)
    ax.axis("off")
    stub = v2.fname_stub(idx)
    fig.savefig(f"{OUT_IMAGES}/window_{stub}.{IMG_FORMAT}", dpi=DPI, format="jpg",
                pil_kwargs={"quality": JPEG_QUALITY, "optimize": True})
    return idx


# Populated in the parent before forking; children inherit via copy-on-write,
# so the ~9 GB of signal is shared rather than duplicated 8 times.
_DATA = {}


def _get_window(idx):
    if isinstance(idx, int):
        return _DATA["X"][idx]
    return _DATA["AUG"][idx]


def build_data():
    """Load Part 1 output and reproduce the augmented copies bit-exactly."""
    print("Loading X_windows.pkl (~6 GB)...")
    X, ann, class_map = v2.load_all()
    v2._W["X"], v2._W["ann"] = X, ann

    print("Selecting active windows...")
    active, event_idx = v2.select_active_indices(ann)

    print("Reproducing augmented copies (replaying the seeded RNG)...")
    aug_ids = v2.generate_augmented_windows(event_idx, ann)

    _DATA["X"] = X
    _DATA["AUG"] = v2._AUG_X
    _DATA["get"] = _get_window
    return active + aug_ids, X, ann


def preview(ids, X, ann, n=6):
    """Old vs new render, side by side, so the change can be judged by eye."""
    os.makedirs(OUT_PREVIEW, exist_ok=True)
    picks = [i for i in ids if isinstance(i, int)
             and not (len(ann[i]["events"]) == 1
                      and ann[i]["events"][0]["label"] == "Normal")][:n]
    for idx in picks:
        w = X[idx]
        fig, axes = plt.subplots(1, 2, figsize=(22, 11), dpi=85)
        for ax, (amp, colored, title) in zip(axes, [
            (v2.AMPLITUDE_SCALE, False, f"CURRENT  amplitude={v2.AMPLITUDE_SCALE}, all black"),
            (AMPLITUDE_SCALE, True, f"NEW  amplitude={AMPLITUDE_SCALE}, 6-colour cycle"),
        ]):
            off = 0.0
            for ch in range(w.shape[0]):
                s = w[ch] - w[ch].mean()
                sd = s.std()
                s = s * (amp / sd) if sd > 0 else s * amp
                ax.plot(s + off, linewidth=LINEWIDTH,
                        color=CHANNEL_COLORS[ch % len(CHANNEL_COLORS)] if colored else "black")
                off += CHANNEL_SPACING
            ax.set_xlim(0, w.shape[1])
            ax.set_ylim(-CHANNEL_SPACING, off)
            ax.axis("off")
            ax.set_title(title, fontsize=13, weight="bold")
        fig.tight_layout()
        fig.savefig(f"{OUT_PREVIEW}/compare_{idx:06d}.jpg", dpi=85,
                    pil_kwargs={"quality": 90})
        plt.close(fig)
    print(f"Wrote {len(picks)} comparisons to {OUT_PREVIEW}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 74)
    print("RE-RENDER v6" + ("  [PREVIEW]" if args.preview else ""))
    print(f"  amplitude {v2.AMPLITUDE_SCALE} -> {AMPLITUDE_SCALE}")
    print(f"  colour    all-black -> {len(CHANNEL_COLORS)}-colour cycle")
    print(f"  labels    UNCHANGED (reusing yolo_labels/)")
    print("=" * 74)

    ids, X, ann = build_data()
    print(f"\n{len(ids)} images to render")

    if args.preview:
        preview(ids, X, ann)
        print(f"\nDone in {time.time()-t0:.0f}s - inspect {OUT_PREVIEW}/ "
              f"then re-run without --preview")
        return

    os.makedirs(OUT_IMAGES, exist_ok=True)
    print(f"Rendering with {N_WORKERS} workers -> {OUT_IMAGES}/")

    # fork so the loaded signal is shared copy-on-write, not pickled per worker
    ctx = mp.get_context("fork")
    with ctx.Pool(N_WORKERS) as pool:
        for _ in tqdm(pool.imap_unordered(render_one, ids, chunksize=32),
                      total=len(ids), desc="render"):
            pass

    n = len([f for f in os.listdir(OUT_IMAGES) if f.endswith(f".{IMG_FORMAT}")])
    print(f"\nRendered {n} images in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
