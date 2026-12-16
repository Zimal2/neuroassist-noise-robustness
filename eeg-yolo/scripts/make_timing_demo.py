"""
CLINICAL DEMONSTRATION OF THE ANNOTATION TIMING PROBLEM
=======================================================
Built to show a neurologist, on real recordings, why the event boxes cannot be
trusted to better than about a second - and to ask them which convention their
annotation software used.

THE PROBLEM
-----------
Event position is computed as   event time  -  recording start time.

  * event times in the CSV carry MILLISECONDS   (e.g. 15:06:50.561)
  * the recording start ("File Start") does NOT (e.g. 15:06:50)

1,165 of 1,189 annotated recordings (98%) are like this. The fractional part of
the recording's start was never written down, so the subtraction inherits an
unknown error of up to one second, identical for every event in that recording.

Each figure shows one real event with:
  GREEN  solid  - where we currently place the box
  AMBER  shaded - every position the event could actually occupy
  GREY   dashed - the same box at 0.25 / 0.50 / 0.75 s displacement

Usage:  python3 make_timing_demo.py
"""
import json, os, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import mne
mne.set_log_level("ERROR")
import loadWindows as LW, build_merged_dataset as B

OUT = "timing_issue_demo"
WIN = 4.0
SAMPLES = [
    ("ffh_2024_0000131", 732.561),
    ("ffh_2024_0000282", 604.643),
    ("ffh_2024_0000246", 987.156),
    ("ffh_2024_0000181", 587.027),
    ("ffh_2024_0000336", 1082.669),
]

man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
os.makedirs(OUT, exist_ok=True)

for rid, ev_start in SAMPLES:
    rec = man[rid]
    raw = mne.io.read_raw_edf(rec["edf"], preload=True, verbose=False)
    names = {n.strip().upper(): n for n in raw.ch_names}
    raw.pick([names[c] for c in B.STD_CHANNELS])
    if float(raw.info["sfreq"]) != 200.0:
        raw.resample(200.0)
    sf = float(raw.info["sfreq"])
    data = raw.get_data(units="uV")

    _, evs = LW.parse_csv_events(rec["csv"])
    ev = min(evs, key=lambda e: abs(e["event_start"] - ev_start))
    dur = ev["event_end"] - ev["event_start"]

    # centre a 4 s window on the event
    w0 = max(0.0, ev["event_start"] - (WIN - dur) / 2.0)
    s0 = int(round(w0 * sf))
    win = data[:, s0:s0 + int(WIN * sf)]
    t = np.arange(win.shape[1]) / sf

    fig, ax = plt.subplots(figsize=(13, 8.5))
    off = 0.0
    for ch in range(win.shape[0]):
        s = win[ch] - win[ch].mean()
        sd = s.std()
        ax.plot(t, (s * (70.0 / sd) if sd > 0 else s * 70.0) + off,
                lw=0.7, color=B.CHANNEL_COLORS[ch % len(B.CHANNEL_COLORS)])
        ax.text(-0.06, off, B.STD_CHANNELS[ch], fontsize=8, va="center", ha="right")
        off += B.CHANNEL_SPACING
    ax.set_ylim(-B.CHANNEL_SPACING, off)
    ax.set_xlim(0, WIN)
    ax.set_yticks([])
    ax.set_xlabel("seconds within this 4-second window", fontsize=11)

    a = ev["event_start"] - w0
    b = ev["event_end"] - w0
    # the fraction that was discarded makes the TRUE event EARLIER than computed
    ax.add_patch(mpatches.Rectangle((max(a - 1.0, 0), -B.CHANNEL_SPACING),
                                    (b - a) + min(1.0, a), off + B.CHANNEL_SPACING,
                                    color="#FFB300", alpha=0.18, zorder=0))
    for d, lab in [(0.25, None), (0.50, None), (0.75, None)]:
        ax.add_patch(mpatches.Rectangle((a - d, -B.CHANNEL_SPACING), b - a,
                                        off + B.CHANNEL_SPACING, fill=False,
                                        edgecolor="#777777", lw=1.1, ls="--"))
    ax.add_patch(mpatches.Rectangle((a, -B.CHANNEL_SPACING), b - a,
                                    off + B.CHANNEL_SPACING, fill=False,
                                    edgecolor="#00A000", lw=2.6))

    df = pd.read_csv(rec["csv"])
    fstart = str(df["File Start"].dropna().iloc[0])
    ax.set_title(
        "%s   —   %s   (duration %.2f s)\n"
        "CSV  File Start = %s  (no milliseconds)   |   event marked to the millisecond\n"
        "GREEN = where we place it   ·   AMBER = every position it could truly occupy   "
        "·   GREY = 0.25 / 0.50 / 0.75 s displaced"
        % (rid, ev["label"], dur, fstart), fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "%s_timing.png" % rid), dpi=130)
    plt.close(fig)

    shutil.copy(rec["csv"], os.path.join(OUT, "%s.csv" % rid))
    print("wrote %s_timing.png  (+ csv)  event %.3f-%.3f s, box %.2f-%.2f in window"
          % (rid, ev["event_start"], ev["event_end"], a, b))
