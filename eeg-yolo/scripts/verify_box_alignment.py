"""
BOX ALIGNMENT VERIFIER
======================
Answers "is this box actually on the right channels and the right seconds?" by
re-rendering one window with everything the plain 640px image hides:

  - channel name printed against every trace, in plot order (FP1 at the BOTTOM,
    A2 at the top - matplotlib y grows upward, which is why channels_y_bbox
    flips with 1 - y/total)
  - a second axis in seconds, 0..10 within the window
  - the YOLO box from yolo_labels_merged7/ drawn in orange
  - the channels the annotator ACTUALLY named, from the source CSV, highlighted
    in bold with a marker - so you can see directly whether the box span equals
    the named set or swallowed channels in between

Usage:
    python3 verify_box_alignment.py <stub> [<stub> ...]
    python3 verify_box_alignment.py ffh_2024_0000131_w0073

Output: box_alignment_checks/<stub>_check.png
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

import loadWindows as LW

# must match build_merged_dataset.py exactly
STD_CHANNELS = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
                "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "PZ", "CZ", "A1", "A2"]
CHANNEL_SPACING = 270
AMPLITUDE_SCALE = 70
CHANNEL_BOX_PAD_FACTOR = 1.15
WINDOW_SEC = 10.0
CHANNEL_COLORS = ["#1f77b4", "#d62728", "#000000", "#ff7f0e", "#9467bd", "#2ca02c"]

MANIFEST = "eeg_data/merged_manifest.json"
LABELS = "yolo_labels_merged7"
OUT = "box_alignment_checks"

CLASS_NAMES = ["Delta Slow Wave", "Polyspike", "Sharp Wave", "Sharp and Slow Wave",
               "Spike and Wave", "Theta Wave", "Low Voltage"]


def scale_signal(sig):
    return sig * AMPLITUDE_SCALE / max(np.abs(sig).max(), 1e-9) * 1.0


def resolve_channel_indices(ch_str):
    """Same rule build_merged_dataset.py uses: split on whitespace, take the
    electrode before any '-', match against STD_CHANNELS."""
    if not ch_str or ch_str in ("Unknown", "All"):
        return []
    upper = [n.upper() for n in STD_CHANNELS]
    idx = []
    for tok in str(ch_str).split():
        name = tok.split("-")[0].strip().upper()
        if name in upper:
            idx.append(upper.index(name))
    return sorted(set(idx))


def find_recording(rec_id):
    man = json.load(open(MANIFEST))
    for r in man["recordings"]:
        if r["rec_id"] == rec_id:
            return r
    raise SystemExit("recording %s not in manifest" % rec_id)


def load_window(rec, widx):
    raw = mne.io.read_raw_edf(rec["edf"], preload=True, verbose=False)
    names = {n.strip().upper(): n for n in raw.ch_names}
    raw.pick([names[c] for c in STD_CHANNELS])
    data = raw.get_data(units="uV")
    sfreq = float(raw.info["sfreq"])
    n = int(WINDOW_SEC * sfreq)
    return data[:, widx * n:(widx + 1) * n], sfreq


def check(stub):
    rec_id, wtag = stub.rsplit("_w", 1)
    widx = int(wtag)
    rec = find_recording(rec_id)
    win, sfreq = load_window(rec, widx)
    w0 = widx * WINDOW_SEC

    # events of this window, straight from the annotation CSV
    _, evs = LW.parse_csv_events(rec["csv"])
    in_win = [e for e in evs
              if e["event_end"] > w0 and e["event_start"] < w0 + WINDOW_SEC]

    # boxes as actually written to disk
    boxes = []
    lpath = os.path.join(LABELS, stub + ".txt")
    if os.path.exists(lpath):
        for line in open(lpath):
            p = line.split()
            if len(p) == 5:
                boxes.append((int(p[0]), *map(float, p[1:])))

    named = sorted({i for e in in_win for i in resolve_channel_indices(e.get("channel"))})

    fig, ax = plt.subplots(figsize=(13, 9), dpi=110)
    n_ch = len(STD_CHANNELS)
    t = np.arange(win.shape[1]) / sfreq

    for ch in range(n_ch):
        y = scale_signal(win[ch]) + ch * CHANNEL_SPACING
        hot = ch in named
        ax.plot(t, y, lw=1.4 if hot else 0.7,
                color=CHANNEL_COLORS[ch % len(CHANNEL_COLORS)],
                alpha=1.0 if hot else 0.45)
        ax.text(-0.28, ch * CHANNEL_SPACING, STD_CHANNELS[ch],
                va="center", ha="right", fontsize=9,
                fontweight="bold" if hot else "normal",
                color="#0b0b0b" if hot else "#898781")
        if hot:
            ax.plot(-0.10, ch * CHANNEL_SPACING, marker="o", ms=5,
                    color="#eb6834", clip_on=False)

    # the box, converted back out of YOLO coords into (seconds, plot y)
    y_min, y_max = -CHANNEL_SPACING, n_ch * CHANNEL_SPACING
    total = y_max - y_min
    for cid, cx, cy, bw, bh in boxes:
        x0 = (cx - bw / 2) * WINDOW_SEC
        x1 = (cx + bw / 2) * WINDOW_SEC
        top = (cy - bh / 2) * total
        bot = (cy + bh / 2) * total
        py1 = y_max - top      # undo the 1 - y/total flip
        py0 = y_max - bot
        ax.add_patch(plt.Rectangle((x0, py0), x1 - x0, py1 - py0,
                                   fill=False, ec="#eb6834", lw=2.2))
        ax.text(x0, py1 + 40, CLASS_NAMES[cid], color="#eb6834",
                fontsize=10, fontweight="bold")

    ax.set_xlim(0, WINDOW_SEC)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("seconds within window")
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    lines = ["%s   (recording %s, window %d = %.0f-%.0f s)"
             % (stub, rec_id, widx, w0, w0 + WINDOW_SEC),
             "annotation source: %s" % rec["csv_source"]]
    for e in in_win:
        idx = resolve_channel_indices(e.get("channel"))
        span = (max(idx) - min(idx) + 1) if idx else 0
        lines.append("  %s  %.2f-%.2f s  |  %d channels named, box spans %d rows%s"
                     % (e["label"], e["event_start"] - w0, e["event_end"] - w0,
                        len(idx), span,
                        "  <-- %d SWALLOWED" % (span - len(idx)) if span > len(idx) else ""))
    ax.set_title("\n".join(lines), fontsize=10, loc="left", color="#0b0b0b")

    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, stub + "_check.png")
    fig.tight_layout()
    fig.savefig(dst, bbox_inches="tight")
    plt.close(fig)
    print("wrote %s" % dst)
    for l in lines[1:]:
        print(" ", l)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for s in sys.argv[1:]:
        check(s)
