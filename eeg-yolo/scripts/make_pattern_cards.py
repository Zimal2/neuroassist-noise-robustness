"""
PATTERN CARDS
=============
The 640px training renders are too coarse to read morphology - a 0.4 s spike is
~25 px wide across a 10 s window. This zooms in.

For every example in class_examples/manifest.json it goes back to the raw EDF,
cuts the annotated time range with context either side, keeps only the channels
the annotator named, and plots them large. One card per class, 5 events on it.

It also MEASURES each event so the descriptions are grounded in this corpus and
not in a textbook:
  - duration (s), from the CSV
  - channels named
  - peak frequency inside the box (Welch, on the named channels)
  - peak-to-peak amplitude inside the box AS A RATIO to the pre-event baseline

NOTE ON AMPLITUDE: both source datasets ship amplitude-normalised (this corpus
runs +/-7.3 with std 0.65), so mne's `units="uV"` is meaningless here - the
numbers are arbitrary units. Only the event/baseline RATIO carries information,
which is what the cards print.

Output: pattern_cards/<id>_<Class>_pattern.png
        pattern_cards/measurements.json
"""

import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import welch

import loadWindows as LW

STD_CHANNELS = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
                "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "PZ", "CZ", "A1", "A2"]
WINDOW_SEC = 10.0
CONTEXT_SEC = 1.5          # padding either side of the event
MAX_TRACES = 6             # plot at most this many named channels per event

MANIFEST = "eeg_data/merged_manifest.json"
EXAMPLES = "class_examples/manifest.json"
OUT = "pattern_cards"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
ORANGE = "#eb6834"
BLUE = "#2a78d6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


def resolve_channel_indices(ch_str):
    if not ch_str or ch_str in ("Unknown", "All"):
        return []
    idx = []
    for tok in str(ch_str).split():
        n = tok.split("-")[0].strip().upper()
        if n in STD_CHANNELS:
            idx.append(STD_CHANNELS.index(n))
    return sorted(set(idx))


def load_manifest_recordings():
    man = json.load(open(MANIFEST))
    return {r["rec_id"]: r for r in man["recordings"]}


def read_recording(rec):
    raw = mne.io.read_raw_edf(rec["edf"], preload=True, verbose=False)
    names = {n.strip().upper(): n for n in raw.ch_names}
    raw.pick([names[c] for c in STD_CHANNELS])
    return raw.get_data(units="uV"), float(raw.info["sfreq"])


def chunked_p2p(seg, sfreq, chunk_sec=1.0):
    """Median peak-to-peak over fixed-length chunks.

    Measuring p2p over a whole event instead would be duration-biased: a 9 s
    event sweeps more of the signal than a 1 s one and comes out 'bigger' for
    no physiological reason. That bias made Low Voltage events measure as
    HIGHER amplitude than baseline. Chunking both sides fixes it.
    """
    n = int(chunk_sec * sfreq)
    if n < 8 or seg.shape[1] < n:
        n = seg.shape[1]
        if n < 8:
            return None
    s = seg[:, :(seg.shape[1] // n) * n].reshape(seg.shape[0], -1, n)
    return float(np.median(s.max(axis=2) - s.min(axis=2)))


def measure(seg, sfreq):
    """Peak frequency and duration-unbiased peak-to-peak of one event."""
    if seg.shape[1] < 8:
        return None, None
    nper = min(256, seg.shape[1])
    f, p = welch(seg.mean(axis=0), fs=sfreq, nperseg=nper)
    band = (f >= 0.5) & (f <= 40)
    peak = float(f[band][np.argmax(p[band])]) if band.any() else None
    return peak, chunked_p2p(seg, sfreq)


def recording_baseline(data, chans, sfreq, chunk_sec=1.0):
    """Median peak-to-peak over 1 s chunks of the entire recording, on the same
    channels - a stable reference the event can be compared against."""
    n = int(chunk_sec * sfreq)
    if n < 8 or data.shape[1] < n:
        return None
    seg = data[chans, :(data.shape[1] // n) * n]
    seg = seg.reshape(len(chans), -1, n)
    p2p = seg.max(axis=2) - seg.min(axis=2)
    return float(np.median(p2p))


def main():
    recs = load_manifest_recordings()
    examples = json.load(open(EXAMPLES))
    os.makedirs(OUT, exist_ok=True)
    measurements = defaultdict(list)

    for cname, info in examples.items():
        cid = info["class_id"]
        entries = info["examples"]

        fig, axes = plt.subplots(len(entries), 1,
                                 figsize=(11, 2.35 * len(entries)), dpi=120)
        axes = np.atleast_1d(axes)

        for ax, ent in zip(axes, entries):
            stub = ent["stub"]
            rec_id, wtag = stub.rsplit("_w", 1)
            widx = int(wtag)
            rec = recs[rec_id]
            data, sfreq = read_recording(rec)
            w0 = widx * WINDOW_SEC

            _, evs = LW.parse_csv_events(rec["csv"])
            in_win = [e for e in evs
                      if e["event_end"] > w0 and e["event_start"] < w0 + WINDOW_SEC
                      and e["label"] == cname]
            if not in_win:
                ax.axis("off")
                continue
            e = max(in_win, key=lambda x: x["event_end"] - x["event_start"])

            st = max(0.0, e["event_start"] - w0)
            en = min(WINDOW_SEC, e["event_end"] - w0)
            chans = resolve_channel_indices(e.get("channel")) or list(range(19))

            a = int((w0 + max(0.0, st - CONTEXT_SEC)) * sfreq)
            b = int((w0 + min(WINDOW_SEC, en + CONTEXT_SEC)) * sfreq)
            ea = int((w0 + st) * sfreq)
            eb = int((w0 + en) * sfreq)

            seg_all = data[chans, a:b]
            peak_f, p2p = measure(data[chans, ea:eb], sfreq)
            # Baseline is the WHOLE recording, not the 1.5 s before the event:
            # Low Voltage events routinely fill the window, leaving no local
            # baseline, which made the ratio come out >1 - backwards.
            bg_p2p = recording_baseline(data, chans, sfreq)

            ratio = (p2p / bg_p2p) if (p2p and bg_p2p) else None
            measurements[cname].append({
                "stub": stub, "duration_s": round(en - st, 3),
                "n_channels": len(chans),
                "peak_hz": round(peak_f, 2) if peak_f else None,
                "p2p_au": round(p2p, 2) if p2p else None,
                "baseline_p2p_au": round(bg_p2p, 2) if bg_p2p else None,
                "amplitude_ratio": round(ratio, 2) if ratio else None,
            })

            # pick the traces with the biggest swing inside the event
            order = np.argsort(-(data[chans, ea:eb].max(axis=1)
                                 - data[chans, ea:eb].min(axis=1)))
            show = [chans[i] for i in order[:MAX_TRACES]]

            t = np.arange(seg_all.shape[1]) / sfreq + max(0.0, st - CONTEXT_SEC)
            spacing = np.percentile(np.abs(data[show, a:b]), 99) * 2.4 + 1e-6
            for k, ch in enumerate(show):
                y = data[ch, a:b] - data[ch, a:b].mean() + k * spacing
                ax.plot(t, y, lw=0.9, color=INK if k % 2 == 0 else BLUE)
                ax.text(t[0] - 0.06, k * spacing, STD_CHANNELS[ch], ha="right",
                        va="center", fontsize=8, color=INK_2)

            ax.axvspan(st, en, color=ORANGE, alpha=0.13, lw=0)
            ax.axvline(st, color=ORANGE, lw=1.1)
            ax.axvline(en, color=ORANGE, lw=1.1)

            ax.set_xlim(t[0] - 0.25, t[-1])
            ax.set_yticks([])
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            ax.spines["bottom"].set_color(MUTED)
            ax.tick_params(colors=MUTED, labelsize=8)
            ax.set_title(
                "%s   %.2f s   %d channels   peak %.1f Hz   "
                "amplitude x%.2f of recording median" % (
                    stub, en - st, len(chans), peak_f or 0, ratio or 0),
                fontsize=9, loc="left", color=INK_2, pad=4)

        axes[-1].set_xlabel("seconds within the 10 s window   "
                            "(shaded = the annotated event)",
                            fontsize=9, color=INK_2)
        fig.suptitle("%s" % cname, fontsize=15, fontweight="bold",
                     color=INK, x=0.02, ha="left", y=0.998)
        fig.tight_layout(rect=[0, 0, 1, 0.985])
        safe = cname.replace(" ", "_")
        dst = os.path.join(OUT, "%d_%s_pattern.png" % (cid, safe))
        fig.savefig(dst, bbox_inches="tight")
        plt.close(fig)
        print("wrote", dst)

    json.dump(measurements, open(os.path.join(OUT, "measurements.json"), "w"),
              indent=2)


if __name__ == "__main__":
    main()
