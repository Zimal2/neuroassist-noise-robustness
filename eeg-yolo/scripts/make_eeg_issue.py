"""
BUILD THE `EEG_ISSUE/` EVIDENCE PACK
====================================
One recording that exists in BOTH datasets, with both annotation passes and both
raw EDFs, plus figures showing what disagrees. Everything is copied byte-for-byte
from the source corpora so it can be re-checked in any EEG viewer.

The pack demonstrates three separate issues on the same file:

  1. The two EDFs are the SAME recording. Overlay the raw traces and they sit on
     top of each other (r > 0.999). Only the extra ECG channel and a rewritten
     measurement date differ - which is why byte hashing never found these 116
     cross-dataset duplicates.

  2. The two annotation passes DISAGREE - different event counts, different
     times, different class calls on identical signal. This is the question for
     the neurologist, and it is the project's binding accuracy limit.

  3. NMT-4K's `Start time` column is wrong on this file by exactly one hour,
     while its `Processed Start Time` column is right. The `beg` sample index
     agrees with `Processed`. Our loader reads `Start time`. This is OUR bug and
     it is fixable - see the README.

Usage:  python3 make_eeg_issue.py
Output: EEG_ISSUE/
"""

import csv
import hashlib
import json
import os
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mne
import numpy as np

# Recordings that exist in BOTH corpora. Add a (old_id, nmt4k_id, split) triple
# to include another; everything below is derived from it.
RECORDINGS = [("0000131", "mh_2020_0000131", "train"),
              ("0000026", "mh_2020_0000026", "train")]


def sources(old_id, new_id, split):
    return {
        "NMT_events_old": {
            "edf": "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/abnormal/%s.edf" % old_id,
            "csv": "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/csv/%d.csv" % int(old_id),
            "label": "NMT-Events (older dataset)",
        },
        "NMT_4K": {
            "edf": "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG/%s/abnormal/edf/%s.edf" % (split, new_id),
            "csv": "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG/%s/abnormal/annotations/%s.csv" % (split, new_id),
            "label": "NMT-4K (newer dataset)",
        },
    }


REC = RECORDINGS[0][0]
SRC = sources(*RECORDINGS[0])
OUT = "EEG_ISSUE"
PLOT_CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
           "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "PZ", "CZ"]
TIME = re.compile(r"^\s*(\d{1,2}):(\d{1,2}):(\d{1,2})(?::(\d{1,3}))?\s*$")
COL = {"NMT_events_old": "#1f77b4", "NMT_4K": "#d62728"}


def secs(t):
    if t is None:
        return None
    m = TIME.match(str(t).strip())
    if not m:
        return None
    h, mi, s, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + (int(ms) / 1000 if ms else 0)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_events(csv_path, use_processed=False):
    """-> list of dicts with t0/t1 seconds from recording start."""
    with open(csv_path, newline="", errors="ignore") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return [], None
    fs = secs(rows[0].get("File Start"))
    scol = "Processed Start Time" if use_processed and "Processed Start Time" in rows[0] else "Start time"
    ecol = "Processed Stop Time" if use_processed and "Processed Stop Time" in rows[0] else "End time"
    out = []
    for r in rows:
        a, b = secs(r.get(scol)), secs(r.get(ecol))
        if a is None or b is None or fs is None:
            continue
        t0, t1 = a - fs, b - fs
        if t1 < t0:
            t0, t1 = t1, t0
        out.append({"t0": t0, "t1": t1,
                    "label": (r.get("Comment") or "").strip(),
                    "chans": (r.get("Channel names") or "").strip(),
                    "beg": r.get("beg")})
    return out, fs


def load(tag):
    raw = mne.io.read_raw_edf(SRC[tag]["edf"], preload=True, verbose="ERROR")
    return raw


def norm_label(s):
    return re.sub(r"s$", "", s.strip().lower())


# --------------------------------------------------------------- figure 1
def fig_signals_identical(raws, t0=120.0, dur=10.0, path=None):
    fig, axes = plt.subplots(4, 1, figsize=(14, 9), sharex=True)
    fig.suptitle("1. The two EDFs are the SAME recording, from the same patient\n"
                 "same 10 s from each file, overlaid - same waveform, same timing",
                 fontsize=13, fontweight="bold")
    for ax, ch in zip(axes, ["FP1", "F3", "C3", "O1"]):
        for tag, raw in raws.items():
            i = raw.ch_names.index(ch)
            sf = raw.info["sfreq"]
            a, b = int(t0 * sf), int((t0 + dur) * sf)
            sig = raw.get_data(picks=[i], start=a, stop=b)[0]
            t = np.arange(len(sig)) / sf + t0
            ax.plot(t, sig, lw=2.2 if tag == "NMT_events_old" else 1.0,
                    alpha=0.55 if tag == "NMT_events_old" else 1.0,
                    color=COL[tag], label=SRC[tag]["label"])
        ax.set_ylabel("%s\n(uV)" % ch)
        ax.grid(alpha=0.25)
    # correlation over the shared channels, plus the amplitude scale difference
    rs, scales = [], []
    for ch in PLOT_CH:
        a = raws["NMT_events_old"].get_data(picks=[raws["NMT_events_old"].ch_names.index(ch)])[0]
        b = raws["NMT_4K"].get_data(picks=[raws["NMT_4K"].ch_names.index(ch)])[0]
        n = min(len(a), len(b))
        rs.append(np.corrcoef(a[:n], b[:n])[0, 1])
        scales.append(np.std(b[:n]) / max(np.std(a[:n]), 1e-12))
    axes[0].legend(loc="upper right", fontsize=9)
    axes[-1].set_xlabel("seconds from start of recording")
    fig.text(0.5, 0.028,
             "Pearson r across all %d shared channels: median %.4f, min %.4f, at ZERO time lag"
             % (len(rs), float(np.median(rs)), min(rs)),
             ha="center", fontsize=11, fontweight="bold")
    fig.text(0.5, 0.004,
             "Not bit-identical: NMT-4K re-exported these files, and its amplitudes are "
             "%.1f%% larger (median). But same waveform, same timing, same length - one recording."
             % (100 * (float(np.median(scales)) - 1)),
             ha="center", fontsize=9.5, color="#444444")
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return rs


# --------------------------------------------------------------- figure 2
def fig_timeline(ev_old, ev_4k, dur, path):
    labels = sorted({norm_label(e["label"]) for e in ev_old + ev_4k})
    cmap = plt.get_cmap("tab10")
    lc = {l: cmap(i % 10) for i, l in enumerate(labels)}

    fig, ax = plt.subplots(figsize=(15, 5))
    for y, (tag, evs) in enumerate([("NMT_events_old", ev_old), ("NMT_4K", ev_4k)]):
        for e in evs:
            ax.add_patch(mpatches.Rectangle(
                (e["t0"], y - 0.34), max(e["t1"] - e["t0"], 0.8), 0.68,
                facecolor=lc[norm_label(e["label"])], edgecolor="black", lw=0.4))
    ax.set_xlim(0, dur)
    ax.set_ylim(-0.8, 1.8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["NMT-Events\n(%d events)" % len(ev_old),
                        "NMT-4K\n(%d events)" % len(ev_4k)], fontsize=11)
    ax.set_xlabel("seconds from start of recording")
    ax.set_title("2. Same signal, two annotators - what each one marked\n"
                 "every bar is one marked event; colour = class",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(handles=[mpatches.Patch(color=lc[l], label=l) for l in labels],
              loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=min(len(labels), 5))
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------- figure 3
def _merge(evs, t0, t1, gap=0.35):
    """Collapse events that overlap in time into one span per class.

    The annotators mark the same discharge once PER CHANNEL, so a single spike
    can appear as 6 rows. Drawn raw, the class labels print on top of each other
    and the figure is unreadable.
    """
    sel = [e for e in evs if not (e["t1"] < t0 or e["t0"] > t1)]
    out = []
    for e in sorted(sel, key=lambda x: x["t0"]):
        lab = norm_label(e["label"])
        if out and out[-1]["label"] == lab and e["t0"] - out[-1]["t1"] <= gap:
            out[-1]["t1"] = max(out[-1]["t1"], e["t1"])
            out[-1]["n"] += 1
            out[-1]["chans"].add(e["chans"])
        else:
            out.append({"t0": e["t0"], "t1": e["t1"], "label": lab,
                        "n": 1, "chans": {e["chans"]}})
    return out


def resolve_channels(ch_str):
    """'FZ PZ CZ' -> row indices into PLOT_CH. Same rule build_merged_dataset.py
    uses: split on whitespace, take the electrode before any '-'."""
    if not ch_str or ch_str.strip() in ("Unknown", "All"):
        return list(range(len(PLOT_CH)))
    out = []
    for tok in ch_str.replace(",", " ").split():
        name = tok.split("-")[0].strip().upper()
        if name in PLOT_CH:
            out.append(PLOT_CH.index(name))
    return sorted(set(out)) or list(range(len(PLOT_CH)))


def group_events(evs, gap=1.0):
    """Cluster events that overlap or nearly touch in time.

    The annotators mark one discharge once PER CHANNEL, so a single spike is
    several CSV rows at the same instant. One figure per cluster keeps every row
    as its own box while giving one picture per actual event.
    """
    groups = []
    for e in sorted(evs, key=lambda x: x["t0"]):
        if groups and e["t0"] - groups[-1]["t1"] <= gap:
            groups[-1]["rows"].append(e)
            groups[-1]["t1"] = max(groups[-1]["t1"], e["t1"])
        else:
            groups.append({"t0": e["t0"], "t1": e["t1"], "rows": [e]})
    return groups


def fig_annotated_events(raw, evs, out_dir, rec_name, dataset_label, note=None):
    """One figure per event cluster: the EEG with this CSV's boxes drawn on it.

    A box spans the TIME the annotator gave (x) and the CHANNELS they named (y),
    which is exactly the 2-D target the detector is trained to predict.
    """
    sf = raw.info["sfreq"]
    idx = [raw.ch_names.index(c) for c in PLOT_CH]
    total = raw.n_times / sf
    classes = sorted({norm_label(e["label"]) for e in evs})
    cmap = plt.get_cmap("tab10")
    ccol = {c: cmap(i % 10) for i, c in enumerate(classes)}

    written = []
    for n, g in enumerate(group_events(evs), 1):
        pad = max(3.0, (g["t1"] - g["t0"]) * 0.6)
        w0 = max(0.0, g["t0"] - pad)
        w1 = min(total, max(g["t1"] + pad, w0 + 10.0))
        a, b = int(w0 * sf), int(w1 * sf)
        data = raw.get_data(picks=idx, start=a, stop=b)
        step = 6.0 * float(np.median(data.std(axis=1)))
        t = np.arange(data.shape[1]) / sf + w0

        fig, ax = plt.subplots(figsize=(15, 10))
        for k in range(len(PLOT_CH)):
            ax.plot(t, data[k] + (len(PLOT_CH) - 1 - k) * step,
                    lw=0.7, color="#222222", zorder=2)

        for e in g["rows"]:
            rows = resolve_channels(e["chans"])
            ytop = (len(PLOT_CH) - 1 - min(rows)) * step + step * 0.55
            ybot = (len(PLOT_CH) - 1 - max(rows)) * step - step * 0.55
            lab = norm_label(e["label"])
            ax.add_patch(mpatches.Rectangle(
                (e["t0"], ybot), max(e["t1"] - e["t0"], 0.04), ytop - ybot,
                facecolor=ccol[lab], alpha=0.16, edgecolor=ccol[lab],
                lw=2.0, zorder=3))
            ax.text(e["t0"], ytop, " %s " % e["label"].strip(),
                    va="bottom", ha="left", fontsize=8.5, fontweight="bold",
                    color=ccol[lab], zorder=5,
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))

        ax.set_yticks([(len(PLOT_CH) - 1 - k) * step for k in range(len(PLOT_CH))])
        ax.set_yticklabels(PLOT_CH, fontsize=9)
        ax.set_ylim(-step * 1.2, len(PLOT_CH) * step)
        ax.set_xlim(w0, w1)
        ax.grid(axis="x", alpha=0.3, zorder=0)

        kinds = sorted({e["label"].strip() for e in g["rows"]})
        ax.set_title("%s  -  %s\nevent %d of %d at t = %.2f s   |   %s   |   "
                     "%d annotation row%s (the same discharge marked on several channels)"
                     % (rec_name, dataset_label, n, len(group_events(evs)), g["t0"],
                        " + ".join(kinds), len(g["rows"]),
                        "" if len(g["rows"]) == 1 else "s"),
                     fontsize=12, fontweight="bold", pad=14)
        ax.set_xlabel("seconds from start of recording        "
                      "(amplitude in the corpora's normalised units, not microvolts)")
        ax.legend(handles=[mpatches.Patch(facecolor=ccol[c], alpha=0.3,
                                          edgecolor=ccol[c], lw=2, label=c)
                           for c in kinds and sorted({norm_label(e["label"]) for e in g["rows"]})],
                  loc="lower right", fontsize=9, title="event type")
        if note:
            fig.text(0.5, 0.005, note, ha="center", fontsize=9, color="#a00000")

        safe = re.sub(r"[^a-z0-9]+", "_", norm_label(g["rows"][0]["label"])).strip("_")
        p = os.path.join(out_dir, "%s_event%02d_%06.1fs_%s.png"
                         % (rec_name, n, g["t0"], safe))
        fig.tight_layout(rect=[0, 0.02, 1, 1] if note else None)
        fig.savefig(p, dpi=110)
        plt.close(fig)
        written.append(os.path.basename(p))
    return written


def fig_window(raw, t0, dur, ev_old, ev_4k, path, title):
    sf = raw.info["sfreq"]
    a, b = int(t0 * sf), int((t0 + dur) * sf)
    idx = [raw.ch_names.index(c) for c in PLOT_CH]
    data = raw.get_data(picks=idx, start=a, stop=b)
    # the corpora ship amplitude-normalised signals (EDF says 'uV' but the
    # physical range is +-4), so a fixed uV step draws flat lines. Scale to the
    # data instead and print an explicit calibration bar.
    step = 6.0 * float(np.median(data.std(axis=1)))
    t = np.arange(data.shape[1]) / sf + t0

    fig, ax = plt.subplots(figsize=(14, 10))
    for k, ch in enumerate(PLOT_CH):
        ax.plot(t, data[k] + (len(PLOT_CH) - 1 - k) * step, lw=0.7, color="#222222")
    ax.set_yticks([(len(PLOT_CH) - 1 - k) * step for k in range(len(PLOT_CH))])
    ax.set_yticklabels(PLOT_CH, fontsize=9)
    ax.set_ylim(-step, len(PLOT_CH) * step)
    ax.set_xlim(t0, t0 + dur)

    for tag, evs, row in [("NMT_events_old", ev_old, 0), ("NMT_4K", ev_4k, 1)]:
        for g in _merge(evs, t0, t0 + dur):
            lo, hi = max(g["t0"], t0), min(g["t1"], t0 + dur)
            ax.axvspan(lo, hi, color=COL[tag], alpha=0.18, lw=0)
            ax.annotate("%s: %s%s" % (SRC[tag]["label"].split(" (")[0], g["label"],
                                      "" if g["n"] == 1 else " (x%d ch)" % g["n"]),
                        xy=((lo + hi) / 2, 1.012 + 0.030 * row),
                        xycoords=("data", "axes fraction"), ha="center",
                        fontsize=8.5, color=COL[tag], fontweight="bold",
                        annotation_clip=False)

    # calibration bar
    ax.plot([t0 + dur * 0.965] * 2, [-step * 0.75, -step * 0.75 + step / 6],
            color="black", lw=2.2, clip_on=False)
    ax.annotate("%.2g units" % (step / 6), xy=(t0 + dur * 0.955, -step * 0.68),
                ha="right", fontsize=8, color="#333333", annotation_clip=False)

    ax.set_xlabel("seconds from start of recording        "
                  "(amplitude in the corpora's normalised units, not microvolts)")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=40)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------- figure 4
def fig_hour_bug(ev_raw, ev_proc, dur, path):
    rows = [("`Start time`\n(what our loader reads)", ev_raw, "#d62728"),
            ("`Processed Start Time`\n(what `beg` agrees with)", ev_proc, "#2ca02c")]
    fig, ax = plt.subplots(figsize=(15, 4.2))
    for y, (_, evs, c) in enumerate(rows):
        for e in evs:
            ax.add_patch(mpatches.Rectangle((e["t0"], y - 0.3),
                                            max(e["t1"] - e["t0"], 3), 0.6,
                                            facecolor=c, edgecolor="none"))
    ax.axvspan(0, dur, color="#cccccc", alpha=0.45, zorder=0)
    ax.annotate("the recording is only %.0f s long" % dur, xy=(dur / 2, 1.62),
                ha="center", fontsize=10, color="#444444")
    hi = max([e["t1"] for e in ev_raw] + [dur])
    ax.set_xlim(-40, hi * 1.03)
    ax.set_ylim(-0.8, 1.9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_xlabel("seconds from start of recording")
    ax.set_title("3. NMT-4K's two time columns disagree by exactly one hour on this file\n"
                 "reading the wrong one puts every event past the end of the recording",
                 fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_one(rec, src, OUT, prov_all):
    # load() and fig_signals_identical() read the module-level SRC, so rebind it
    # here rather than passing it through every helper
    global REC, SRC
    REC, SRC = rec, src
    fdir = os.path.join(OUT, "figures", "recording_%s" % REC)
    os.makedirs(fdir, exist_ok=True)
    prov = {}
    for tag, s in SRC.items():
        d = os.path.join(OUT, "recording_%s" % REC, tag)
        os.makedirs(d)
        # keep the datasets' own filenames so each file can be traced straight
        # back to its source, and so the two naming schemes stay visible
        edf_name, csv_name = os.path.basename(s["edf"]), os.path.basename(s["csv"])
        shutil.copy2(s["edf"], os.path.join(d, edf_name))
        shutil.copy2(s["csv"], os.path.join(d, csv_name))
        prov[tag] = {"source_edf": s["edf"], "source_csv": s["csv"],
                     "edf_filename": edf_name, "csv_filename": csv_name,
                     "edf_md5": md5(s["edf"]), "edf_bytes": os.path.getsize(s["edf"])}
        print("copied %s: %s + %s" % (tag, edf_name, csv_name))

    raws = {t: load(t) for t in SRC}
    dur = raws["NMT_events_old"].n_times / raws["NMT_events_old"].info["sfreq"]

    ev_old, fs_old = read_events(SRC["NMT_events_old"]["csv"])
    ev_4k_raw, fs_4k = read_events(SRC["NMT_4K"]["csv"], use_processed=False)
    ev_4k, _ = read_events(SRC["NMT_4K"]["csv"], use_processed=True)
    for tag, fs, n in [("old", fs_old, len(ev_old)), ("4K", fs_4k, len(ev_4k))]:
        print("  %s: File Start %.3f s, %d events" % (tag, fs, n))
    prov["duration_sec"] = dur
    prov["n_events"] = {"NMT_events_old": len(ev_old), "NMT_4K": len(ev_4k)}

    F = fdir
    rs = fig_signals_identical(raws, path=os.path.join(F, "1_same_recording.png"))
    prov["signal_correlation"] = {"min": float(min(rs)), "median": float(np.median(rs)),
                                  "note": "zero time lag; not bit-identical (NMT-4K re-export)"}
    print("signal correlation: min %.5f median %.5f" % (min(rs), np.median(rs)))

    fig_timeline(ev_old, ev_4k, dur, os.path.join(F, "2_annotations_disagree.png"))
    fig_hour_bug(ev_4k_raw, ev_4k, dur, os.path.join(F, "3_hour_offset_bug.png"))

    # zoom windows: pick times where the two passes disagree most visibly
    picks = []
    for e in ev_old:
        near = [g for g in ev_4k if not (g["t1"] < e["t0"] - 1 or g["t0"] > e["t1"] + 1)]
        picks.append((e["t0"], "both marked" if near else "ONLY the older dataset marked this"))
    for g in ev_4k:
        near = [e for e in ev_old if not (e["t1"] < g["t0"] - 1 or e["t0"] > g["t1"] + 1)]
        if not near:
            picks.append((g["t0"], "ONLY NMT-4K marked this"))
    seen, chosen = set(), []
    for t, why in sorted(picks):
        k = round(t / 6)
        if k in seen:
            continue
        seen.add(k)
        chosen.append((t, why))
    order = ([p for p in chosen if p[1].startswith("ONLY the older")][:2]
             + [p for p in chosen if p[1].startswith("ONLY NMT-4K")][:2]
             + [p for p in chosen if p[1] == "both marked"][:2])
    for n, (t, why) in enumerate(order, 1):
        t0 = max(0.0, t - 3.0)
        fig_window(raws["NMT_events_old"], t0, 12.0, ev_old, ev_4k,
                   os.path.join(F, "4_%d_window_%03ds.png" % (n, int(t))),
                   "4.%d  t = %.1f s  -  %s\n"
                   "blue = NMT-Events annotator   |   red = NMT-4K annotator" % (n, t, why))
    prov["zoom_windows"] = [{"t": t, "why": w} for t, w in order]
    print("wrote %d zoom windows" % len(order))

    # per-dataset event figures, written INTO each dataset's own folder next to
    # the EDF and CSV they were drawn from
    note4k = ("Boxes placed using this CSV's `Processed Start Time` column. Its raw "
              "`Start time` column is one hour later and would put every box past the "
              "end of the 765 s recording - see README.md.")
    prov["event_figures"] = {}
    for tag, evs, note in [("NMT_events_old", ev_old, None),
                           ("NMT_4K", ev_4k, note4k)]:
        d = os.path.join(OUT, "recording_%s" % REC, tag)
        names = fig_annotated_events(raws[tag], evs, d,
                                     os.path.splitext(prov[tag]["edf_filename"])[0],
                                     SRC[tag]["label"], note=note)
        prov["event_figures"][tag] = names
        print("%s: %d event figures -> %s/" % (tag, len(names), d))

    prov_all["recording_%s" % REC] = prov
    return prov


def main():
    # README.md is hand-written prose, not generated - preserve it across rebuilds
    readme = os.path.join(OUT, "README.md")
    saved = open(readme, "rb").read() if os.path.exists(readme) else None
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    if saved is not None:
        open(readme, "wb").write(saved)
        print("preserved README.md")

    prov_all = {}
    for old_id, new_id, split in RECORDINGS:
        print("\n=== recording %s / %s ===" % (old_id, new_id))
        build_one(old_id, sources(old_id, new_id, split), OUT, prov_all)
    json.dump(prov_all, open(os.path.join(OUT, "provenance.json"), "w"), indent=1)
    print("\nwrote %s/provenance.json for %d recordings" % (OUT, len(prov_all)))


if __name__ == "__main__":
    main()
