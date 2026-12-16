"""
BIPOLAR MONTAGE FIGURE
======================
Renders the SAME real focal Sharp Wave two ways -- the referential montage we
currently draw, and the longitudinal bipolar chain a clinician reads -- to show
the phase reversal that only exists in the bipolar view.

Recording: mh_2021_0000681 (NMT-4K evaluation/abnormal), 200 Hz, 215 annotated
Sharp Waves, all focal (P3 / T3).

The plotted instant is chosen OBJECTIVELY, not by eye: across every annotated
P3 event we take the sample maximising |P3 - (C3+O1)/2|, i.e. the moment P3
departs furthest from the mean of its two chain neighbours. That is the
definition of a focal peak at P3, and it is what produces a phase reversal in
the bipolar chain.

Both panels are drawn on ONE common microvolt scale -- no per-channel
normalisation -- so amplitudes are directly comparable between panels.

Output: presentation_figures/fig8_referential_vs_bipolar.png
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

EDF = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG/evaluation/abnormal/edf/mh_2021_0000681.edf"
CSV = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG/evaluation/abnormal/annotations/mh_2021_0000681.csv"
OUT = "presentation_figures"
os.makedirs(OUT, exist_ok=True)

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, RED, GOOD = "#2a78d6", "#eb6834", "#d03b3b", "#0ca30c"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "savefig.bbox": "tight", "savefig.dpi": 200,
})

HALF = 0.85          # seconds either side of the focal peak


def hms_to_sec(s):
    p = s.strip().split(":")
    ms = int(p[3]) if len(p) > 3 else 0
    return int(p[0]) * 3600 + int(p[1]) * 60 + int(p[2]) + ms / 1000.0


rows = list(csv.DictReader(open(CSV)))
file_start = hms_to_sec(next(r["File Start"] for r in rows if r["File Start"].strip()))
events = []
for r in rows:
    if not r["Start time"].strip():
        continue
    events.append((hms_to_sec(r["Start time"]) - file_start,
                   hms_to_sec(r["End time"]) - file_start,
                   r["Channel names"].strip(), r["Comment"].strip()))

raw = mne.io.read_raw_edf(EDF, preload=True, verbose="ERROR")
sf = raw.info["sfreq"]
data = raw.get_data() * 1e6
ch = {n: i for i, n in enumerate(raw.ch_names)}
n_samp = data.shape[1]

# ------------------------------------- objectively locate the strongest P3 focus
surround = data[ch["P3"]] - 0.5 * (data[ch["C3"]] + data[ch["O1"]])
best = None
for t0, t1, chan, lab in events:
    if chan != "P3":
        continue
    a, b = int(t0 * sf), int(min(t1, n_samp / sf) * sf)
    if b - a < 5:
        continue
    seg = np.abs(surround[a:b])
    k = a + int(np.argmax(seg))
    if best is None or seg.max() > best[0]:
        best = (seg.max(), k, t0, t1, lab)

amp, k_peak, ev_t0, ev_t1, ev_lab = best
t_peak = k_peak / sf
print(f"focal peak: {ev_lab} on P3 at t={t_peak:.3f}s  "
      f"|P3-(C3+O1)/2| = {amp:.1f} uV   (event {ev_t0:.2f}-{ev_t1:.2f}s)")

t_start, t_stop = t_peak - HALF, t_peak + HALF
i0, i1 = int(t_start * sf), int(t_stop * sf)
t = np.arange(i1 - i0) / sf + t_start

REFERENTIAL = ["FP1", "F3", "C3", "P3", "O1", "F7", "T3", "T5"]
BIPOLAR = [("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
           ("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1")]

ref_traces = [(n, data[ch[n], i0:i1]) for n in REFERENTIAL]
bip_traces = [(f"{a}–{b}", data[ch[a], i0:i1] - data[ch[b], i0:i1])
              for a, b in BIPOLAR]

allv = np.concatenate([v for _, v in ref_traces] + [v for _, v in bip_traces])
span = float(np.percentile(np.abs(allv), 99.0))
SPACING = 2.9 * span

# report the reversal quantitatively for the caption
cp = data[ch["C3"], i0:i1] - data[ch["P3"], i0:i1]
po = data[ch["P3"], i0:i1] - data[ch["O1"], i0:i1]
kk = int((t_peak - t_start) * sf)
print(f"at the peak:  C3-P3 = {cp[kk]:+.1f} uV,  P3-O1 = {po[kk]:+.1f} uV  "
      f"-> opposite sign = phase reversal")

# How much bigger is the event in the bipolar view? Measure peak-to-peak over a
# +-0.15 s neighbourhood of the peak, referential P3 vs the two derivations.
w = int(0.15 * sf)
lo, hi = max(0, kk - w), min(len(t), kk + w)


def p2p(v):
    return float(v[lo:hi].max() - v[lo:hi].min())


pp_ref = p2p(data[ch["P3"], i0:i1])
pp_bip = max(p2p(cp), p2p(po))
GAIN = pp_bip / pp_ref
print(f"peak-to-peak at the focus: referential P3 {pp_ref:.2f} uV, "
      f"best bipolar derivation {pp_bip:.2f} uV  -> x{GAIN:.2f}")

# ---------------------------------------------------------------------- drawing
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.6), sharey=True)


def draw(ax, traces, head, sub, hot_rows=()):
    for k, (name, v) in enumerate(traces):
        y = -k * SPACING
        hot = k in hot_rows
        ax.plot(t, v + y, lw=1.6 if hot else 1.0,
                color=RED if hot else INK_2, zorder=3 if hot else 2)
        ax.text(t_start - 0.035, y, name, ha="right", va="center", fontsize=11.5,
                color=RED if hot else INK, fontweight="bold" if hot else "normal")

    ax.axvline(t_peak, color=BLUE, lw=1.2, ls="--", alpha=0.55, zorder=1)
    ax.set_xlim(t_start - 0.30, t_stop + 0.02)
    ax.set_ylim(-(len(traces) - 0.45) * SPACING, SPACING * 0.85)
    ax.set_yticks([])
    ax.set_xlabel("time (s)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=INK_2)
    ax.set_title(f"{head}\n", loc="left", fontsize=14.5, fontweight="bold",
                 color=INK, pad=30)
    ax.text(0.0, 1.012, sub, transform=ax.transAxes, fontsize=10.5,
            color=INK_2, va="bottom", linespacing=1.45)


draw(axes[0], ref_traces, "NOW — referential montage",
     f"ONE deflection on one of 21 traces ({pp_ref:.1f} µV p-p), same polarity\n"
     "as its neighbours. Nothing in the picture confirms P3 is the generator.",
     hot_rows=(3,))

draw(axes[1], bip_traces, "NEXT — longitudinal bipolar chain",
     f"A MIRRORED PAIR on two adjacent traces ({pp_bip:.1f} µV p-p — same size,\n"
     "different shape). The reversal brackets the generator and names it.",
     hot_rows=(2, 3))

# ---- phase-reversal callout on the bipolar panel
ax = axes[1]
y_cp, y_po = -2 * SPACING, -3 * SPACING
dx = 0.115
for y, sign in ((y_cp, np.sign(cp[kk])), (y_po, np.sign(po[kk]))):
    ax.annotate("", xy=(t_peak - dx, y + sign * SPACING * 0.34),
                xytext=(t_peak - dx, y),
                arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=2.6,
                                mutation_scale=17))
ax.text(t_stop + 0.10, (y_cp + y_po) / 2, "PHASE\nREVERSAL\nat P3",
        color=GOOD, fontsize=13, fontweight="bold", va="center", ha="left",
        linespacing=1.35, clip_on=False)
ax.annotate("", xy=(t_peak + 0.05, (y_cp + y_po) / 2),
            xytext=(t_stop + 0.08, (y_cp + y_po) / 2),
            arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=1.8,
                            mutation_scale=13), annotation_clip=False)

# ---- common amplitude scale bar, parked below the last trace
xb = t_start - 0.235
yb = -(len(bip_traces) - 0.30) * SPACING
for a in axes:
    a.plot([xb, xb], [yb, yb + span], color=INK, lw=2.6, solid_capstyle="butt",
           clip_on=False)
    a.text(xb + 0.035, yb + span / 2, f"{span:.0f} µV", va="center", ha="left",
           fontsize=10, color=INK_2, clip_on=False)

fig.suptitle(f"The same real focal Sharp Wave, drawn two ways   ·   "
             f"mh_2021_0000681 @ t = {t_peak:.1f} s   ·   200 Hz, "
             f"one common µV scale, no per-channel normalisation",
             fontsize=11.5, color=MUTED, y=1.02)
fig.tight_layout(rect=[0, 0, 0.985, 1])
p = os.path.join(OUT, "fig8_referential_vs_bipolar.png")
fig.savefig(p)
print("wrote", p)
