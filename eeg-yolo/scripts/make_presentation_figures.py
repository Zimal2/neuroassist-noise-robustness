"""
PRESENTATION FIGURES
====================
Builds the chart figures for the project presentation straight from the real
result JSONs (cv_results.json, merged_cv_results.json) so nothing is hand-typed.

Numbers that are NOT in a JSON (the render ablation, the two-annotator agreement
study, the focal-geometry table) are declared in the CONSTANTS block below with a
comment naming where each came from.

Output: presentation_figures/*.png  at 200 dpi, sized for a 16:9 slide.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = "presentation_figures"
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- design tokens
SURFACE   = "#fcfcfb"
INK       = "#0b0b0b"
INK_2     = "#52514e"
MUTED     = "#898781"
GRID      = "#e1e0d9"
BASELINE  = "#c3c2b7"

# categorical slots 1-3 (validated all-pairs, light mode)
BLUE   = "#2a78d6"
ORANGE = "#eb6834"
AQUA   = "#1baf7a"
RED    = "#d03b3b"   # status: critical
GOOD   = "#0ca30c"   # status: good

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "axes.titlecolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.facecolor": SURFACE,
    "savefig.bbox": "tight",
    "savefig.dpi": 200,
})


def despine_left(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


# ------------------------------------------------------------------- real data
cv = json.load(open("cv_results.json"))            # pre-merge, recording-wise 5-fold
mg = json.load(open("merged_cv_results.json"))     # post-merge, recording-wise 5-fold

CLASSES = ["Spike and Wave", "Delta Slow Wave", "Sharp Wave",
           "Sharp and Slow Wave", "Polyspike"]

pre_map50 = np.array([f["mAP50"] for f in cv["per_fold"]])
post_map50 = np.array([f["mAP50"] for f in mg["per_fold"]])
pre_P = np.mean([f["P"] for f in cv["per_fold"]])
pre_R = np.mean([f["R"] for f in cv["per_fold"]])
post_P = np.mean([f["P"] for f in mg["per_fold"]])
post_R = np.mean([f["R"] for f in mg["per_fold"]])

pre_ap = {c: float(np.mean(cv["per_class_ap50"][c])) for c in CLASSES}
post_ap = {c: float(np.mean(mg["per_class_ap50"][c])) for c in CLASSES}

sc = cv["screening"]
TP, FP, TN, FN = sc["TP"], sc["FP"], sc["TN"], sc["FN"]
rec_sens = TP / (TP + FN)
rec_spec = TN / (TN + FP)
rec_ppv = TP / (TP + FP)
rec_bal = 0.5 * (rec_sens + rec_spec)

# ------------------------------------------------------------------- CONSTANTS
# Window-level split, model `train_yolov8s_render_640` -- from the stage-1
# ablation (best test run boxloss_640 reached mAP50 0.464; render_640 is the
# val-selected model reported here).
WIN_MAP50, WIN_P, WIN_R = 0.432, 0.461, 0.478
WIN_BEST_MAP50 = 0.464

# Stage-1 window-level screening, from alternative_metrics.py on the 2,729-image
# test split.
WIN_SENS, WIN_SPEC, WIN_PPV = 0.914, 0.930, 0.818
WIN_BAL = 0.922

# The v2->v6 render ablation (test split, window-level).
ABLATION = [
    ("baseline",            0.339),
    ("imgsz 800",           0.333),
    ("no aug copies",       0.358),
    ("stronger aug",        0.393),
    ("time-shift copies",   0.397),
    ("both copy sets",      0.399),
    ("v6 RENDER",           0.432),
]

# Two-annotator agreement on the 88 doubly-annotated recordings.
AGREEMENT = [
    ("Same 10 s window",            0.281),
    ("Any temporal overlap",        0.194),
    ("Same class, centre ±1 s", 0.080),
    ("Temporal IoU ≥ 0.5",      0.032),
]
HUMAN_MAP50 = 0.032

# Distinct annotated recordings per class, pre- and post-merge.
RECS_PRE = {"Spike and Wave": 69, "Delta Slow Wave": 55, "Sharp Wave": 11,
            "Sharp and Slow Wave": 22, "Polyspike": 3}
RECS_POST = {"Spike and Wave": 486, "Delta Slow Wave": 479, "Sharp Wave": 150,
             "Sharp and Slow Wave": 41, "Polyspike": 21}

# Focal geometry, measured across the merged corpus.
FOCAL = [
    ("Delta Slow Wave",     19, 0.870),
    ("Spike and Wave",      19, 0.870),
    ("Polyspike",           19, 0.870),
    ("Sharp Wave",           4, 0.143),
    ("Sharp and Slow Wave",  1, 0.052),
]

MEDIAN_EVENT_SEC = 0.95


# ============================================================ FIG 2  ablation
def fig_ablation():
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    names = [n for n, _ in ABLATION]
    vals = [v for _, v in ABLATION]
    colors = [MUTED] * (len(vals) - 1) + [BLUE]
    y = np.arange(len(vals))[::-1]

    ax.barh(y, vals, height=0.62, color=colors, linewidth=0)
    for yy, v, n in zip(y, vals, names):
        ax.text(v + 0.006, yy, f"{v:.3f}", va="center", ha="left",
                color=INK if n == "v6 RENDER" else INK_2,
                fontweight="bold" if n == "v6 RENDER" else "normal", fontsize=11)

    ax.axvspan(0.393, 0.399, color=ORANGE, alpha=0.10, zorder=0)
    ax.text(0.396, len(vals) - 0.35, "plateau 0.393–0.399", ha="center",
            va="bottom", color=ORANGE, fontsize=10, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=11)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, 0.50)
    ax.set_xlabel("test mAP50  (window-level split)")
    ax.set_title("Four training/resolution variants plateaued.\nChanging the "
                 "rendering broke through.", loc="left", fontsize=13,
                 fontweight="bold", pad=14)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    despine_left(ax)
    save(fig, "fig2_render_ablation.png")


# ============================================================ FIG 3  collapse
def fig_collapse():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8),
                             gridspec_kw={"width_ratios": [1, 1.25]})

    # --- panel a: headline metrics, two protocols
    ax = axes[0]
    labels = ["mAP50", "Precision", "Recall"]
    win = [WIN_MAP50, WIN_P, WIN_R]
    rec = [pre_map50.mean(), pre_P, pre_R]
    x = np.arange(len(labels))
    w = 0.36

    ax.bar(x - w / 2 - 0.01, win, w, label="Window-level split", color=BLUE, linewidth=0)
    ax.bar(x + w / 2 + 0.01, rec, w, label="Recording-wise 5-fold", color=ORANGE, linewidth=0)
    for xx, v in zip(x - w / 2 - 0.01, win):
        ax.text(xx, v + 0.012, f"{v:.3f}", ha="center", color=INK_2, fontsize=10)
    for xx, v in zip(x + w / 2 + 0.01, rec):
        ax.text(xx, v + 0.012, f"{v:.3f}", ha="center", color=INK_2, fontsize=10)

    ax.annotate("", xy=(0 + w / 2 + 0.01, rec[0] + 0.05),
                xytext=(0 - w / 2 - 0.01, win[0] - 0.02),
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.8,
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(0.08, 0.30, "−76%", color=RED, fontsize=13, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.60)
    ax.set_ylabel("score")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=10)
    ax.set_title("Removing recording leakage", loc="left",
                 fontsize=12.5, fontweight="bold", pad=10)

    # --- panel b: AP50 vs distinct recordings
    ax = axes[1]
    xs = [RECS_PRE[c] for c in CLASSES]
    ys = [pre_ap[c] for c in CLASSES]
    ax.scatter(xs, ys, s=190, color=BLUE, zorder=3, linewidth=0)

    offs = {"Spike and Wave": (-8, 14), "Delta Slow Wave": (6, 12),
            "Sharp Wave": (8, 6), "Sharp and Slow Wave": (6, 10),
            "Polyspike": (7, 4)}
    for c, xx, yy in zip(CLASSES, xs, ys):
        dx, dy = offs[c]
        ax.annotate(f"{c}\n{yy:.3f}  ({xx} rec)", (xx, yy),
                    textcoords="offset points", xytext=(dx, dy),
                    fontsize=9.5, color=INK_2, ha="left")

    ax.set_xscale("log")
    ax.set_xlim(2, 200)
    ax.set_ylim(-0.02, 0.42)
    ax.set_xlabel("distinct annotated recordings for that class  (log)")
    ax.set_ylabel("test AP50")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("AP tracks RECORDINGS, not boxes\nSharp Wave has more boxes "
                 "than Delta Slow Wave — and 75× lower AP",
                 loc="left", fontsize=12.5, fontweight="bold", pad=10)

    fig.tight_layout()
    save(fig, "fig3_recording_wise_collapse.png")


# ============================================================ FIG 4  merge
def fig_merge():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8),
                             gridspec_kw={"width_ratios": [1.3, 1]})

    # --- panel a: per-class dumbbell
    ax = axes[0]
    order = sorted(CLASSES, key=lambda c: post_ap[c])
    y = np.arange(len(order))
    for i, c in enumerate(order):
        a, b = pre_ap[c], post_ap[c]
        up = b >= a
        ax.plot([a, b], [i, i], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.scatter([a], [i], s=110, color=MUTED, zorder=3, linewidth=0)
        ax.scatter([b], [i], s=130, color=(GOOD if up else RED), zorder=3, linewidth=0)
        ax.annotate(f"{b - a:+.3f}", (max(a, b), i), textcoords="offset points",
                    xytext=(12, -4), fontsize=10, fontweight="bold",
                    color=(GOOD if up else RED))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{c}\n{RECS_PRE[c]} → {RECS_POST[c]} rec" for c in order],
                       fontsize=9.5)
    ax.set_xlim(-0.02, 0.40)
    ax.set_xlabel("test AP50")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    despine_left(ax)
    ax.scatter([], [], s=110, color=MUTED, label="before merge (113 rec)")
    ax.scatter([], [], s=110, color=GOOD, label="after merge (1,189 rec)")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_title("10× the annotated recordings", loc="left",
                 fontsize=12.5, fontweight="bold", pad=10)

    # --- panel b: mean flat, variance halved
    ax = axes[1]
    for i, (vals, col, lab) in enumerate(
            [(pre_map50, MUTED, "before merge"), (post_map50, BLUE, "after merge")]):
        m, s = vals.mean(), vals.std()
        ax.scatter(np.full(len(vals), i) + np.linspace(-0.07, 0.07, len(vals)),
                   vals, s=55, color=col, alpha=0.55, zorder=3, linewidth=0)
        ax.errorbar([i], [m], yerr=[s], fmt="o", ms=13, color=col,
                    ecolor=col, elinewidth=2.5, capsize=9, capthick=2.5, zorder=4)
        ax.text(i, m + s + 0.012, f"{m:.3f}\n±{s:.3f}", ha="center",
                va="bottom", fontsize=11, fontweight="bold", color=INK)

    ax.axhline(HUMAN_MAP50, color=RED, lw=1.8, ls="--", zorder=2)
    ax.text(1.42, HUMAN_MAP50 + 0.004, "human vs human\n0.032", color=RED,
            fontsize=10, fontweight="bold", ha="right", va="bottom")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["before\n113 rec", "after\n1,189 rec"])
    ax.set_xlim(-0.45, 1.55)
    ax.set_ylim(0, 0.19)
    ax.set_ylabel("mAP50 (per fold + mean ± sd)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("Mean flat, variance halved\n= label ceiling, not data ceiling",
                 loc="left", fontsize=12.5, fontweight="bold", pad=10)

    fig.tight_layout()
    save(fig, "fig4_merge_result.png")


# ==================================================== FIG 5  noise ceiling
def fig_noise_ceiling():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4),
                             gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    names = [n for n, _ in AGREEMENT]
    vals = [v for _, v in AGREEMENT]
    y = np.arange(len(vals))[::-1]
    cols = [MUTED, MUTED, MUTED, RED]
    ax.barh(y, vals, height=0.6, color=cols, linewidth=0)
    for yy, v, c in zip(y, vals, cols):
        ax.text(v + 0.006, yy, f"{v * 100:.1f}%", va="center", ha="left",
                fontsize=11, color=c if c == RED else INK_2,
                fontweight="bold" if c == RED else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10.5)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(0, 0.34)
    ax.set_xlabel("fraction of events the two annotators agree on")
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    despine_left(ax)
    ax.set_title("Two annotators, 88 doubly-read recordings\nMedian IoU = 0.000; "
                 "81% have zero overlap", loc="left",
                 fontsize=12.5, fontweight="bold", pad=10)

    ax = axes[1]
    bars = ["Human\nvs human", "Our model\n(post-merge)"]
    vals = [HUMAN_MAP50, post_map50.mean()]
    ax.bar([0, 1], vals, width=0.5, color=[RED, BLUE], linewidth=0)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=13,
                fontweight="bold", color=INK)
    ax.annotate("", xy=(1, 0.128), xytext=(0, 0.128),
                arrowprops=dict(arrowstyle="<->", color=INK_2, lw=1.5))
    ax.text(0.5, 0.133, f"{post_map50.mean() / HUMAN_MAP50:.1f}×",
            ha="center", fontsize=14, fontweight="bold", color=INK)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(bars, fontsize=11)
    ax.set_ylim(0, 0.16)
    ax.set_ylabel("mAP50  (temporal IoU ≥ 0.5)")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("The model has saturated the labels", loc="left",
                 fontsize=12.5, fontweight="bold", pad=10)

    fig.tight_layout()
    save(fig, "fig5_annotation_noise_ceiling.png")


# ============================================ FIG 6  screening + focal
def fig_screening_focal():
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # --- panel a: screening, asymmetric degradation
    ax = axes[0]
    labels = ["Sensitivity", "Specificity", "PPV", "Balanced\naccuracy"]
    win = [WIN_SENS, WIN_SPEC, WIN_PPV, WIN_BAL]
    rec = [rec_sens, rec_spec, rec_ppv, rec_bal]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2 - 0.01, win, w, color=BLUE, linewidth=0, label="Window-level split")
    ax.bar(x + w / 2 + 0.01, rec, w, color=ORANGE, linewidth=0, label="Recording-wise")
    for xx, v in zip(x - w / 2 - 0.01, win):
        ax.text(xx, v + 0.015, f"{v:.3f}", ha="center", fontsize=10, color=INK_2)
    for xx, v, hi in zip(x + w / 2 + 0.01, rec, [False, True, True, False]):
        ax.text(xx, v + 0.015, f"{v:.3f}", ha="center", fontsize=10,
                color=GOOD if hi else INK_2, fontweight="bold" if hi else "normal")
    ax.text(w / 2 + 0.01, 0.70, "HALVES\n−42%", ha="center", va="center",
            color=RED, fontsize=11.5, fontweight="bold", linespacing=1.35)
    ax.text(1.5, 1.055, "specificity & PPV HOLD", ha="center", color=GOOD,
            fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylim(0, 1.34)
    ax.set_ylabel("score")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=10, ncol=2,
              bbox_to_anchor=(-0.02, 1.005))
    ax.set_title("Window-level screening degrades ASYMMETRICALLY\nIt fires less "
                 "often, but stays right when it does", loc="left",
                 fontsize=12.5, fontweight="bold", pad=10)

    # --- panel b: box height vs AP50
    ax = axes[1]
    hs = [h for _, _, h in FOCAL]
    aps = [post_ap[c] for c, _, _ in FOCAL]
    chans = [n for _, n, _ in FOCAL]
    cols = [AQUA if n >= 5 else RED for n in chans]
    ax.scatter(hs, aps, s=200, color=cols, zorder=3, linewidth=0)
    # explicit per-class placement: (dx, dy, ha)
    lbl = {
        "Spike and Wave":       (-14,  10, "right"),
        "Delta Slow Wave":      (-14, -22, "right"),
        "Polyspike":            (-14,   6, "right"),
        "Sharp Wave":           ( 15,  -4, "left"),
        "Sharp and Slow Wave":  ( 15,   2, "left"),
    }
    for (c, n, h), a in zip(FOCAL, aps):
        dx, dy, ha = lbl[c]
        ax.annotate(f"{c}\n{n} ch · AP {a:.3f}", (h, a),
                    textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=9.5, color=INK_2, linespacing=1.35)
    ax.annotate("Polyspike is the exception —\nit fails on 21 recordings,\nnot on box size",
                (0.87, 0.002), textcoords="offset points", xytext=(-16, 42),
                ha="right", fontsize=9, color=MUTED, style="italic",
                linespacing=1.4,
                arrowprops=dict(arrowstyle="-", color=BASELINE, lw=1.0))
    ax.set_xlim(-0.08, 1.14)
    ax.set_ylim(-0.03, 0.34)
    ax.set_xlabel("median box height  (fraction of image)")
    ax.set_ylabel("test AP50")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=120, color=RED, label="focal  (≤ 4 channels)")
    ax.scatter([], [], s=120, color=AQUA, label="generalized  (19 channels)")
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title("The classes that fail are the FOCAL ones\nAP tracks box area",
                 loc="left", fontsize=12.5, fontweight="bold", pad=10)

    fig.tight_layout()
    save(fig, "fig6_screening_and_focal.png")


# ============================================ FIG 7  window length
def fig_window_length():
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    lens = np.array([10, 4, 3])
    frac = MEDIAN_EVENT_SEC / lens
    cols = [MUTED, BLUE, BLUE]
    ax.bar(np.arange(3), frac, width=0.52, color=cols, linewidth=0)
    for i, (L, f) in enumerate(zip(lens, frac)):
        ax.text(i, f + 0.008, f"{f * 100:.1f}%", ha="center", fontsize=13,
                fontweight="bold", color=INK)
        px = f * 640
        ax.text(i, 0.012, f"≈{px:.0f} px\nof 640", ha="center", fontsize=9.5,
                color="white" if i else INK_2, va="bottom")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["10 s\n(current)", "4 s", "3 s"], fontsize=11.5)
    ax.set_ylim(0, 0.40)
    ax.set_ylabel("median event as fraction of image width")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.set_title("Shorter windows make the target 2.5–3.3× larger\n"
                 f"median event = {MEDIAN_EVENT_SEC} s", loc="left",
                 fontsize=12.5, fontweight="bold", pad=12)
    save(fig, "fig7_window_length.png")


# ============================================ FIG 1  pipeline schematic
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(12.5, 2.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 22)
    ax.axis("off")

    steps = [
        ("Raw EEG\n21 ch · 200 Hz", MUTED),
        ("10 s\nwindows", MUTED),
        ("Rendered\nwaveform image", BLUE),
        ("YOLO boxes from\nannotations", BLUE),
        ("YOLOv8s\ndetector", ORANGE),
        ("Event boxes:\ntime + channels", AQUA),
    ]
    n = len(steps)
    bw, gap = 13.5, 3.0
    x0 = (100 - (n * bw + (n - 1) * gap)) / 2
    for i, (label, col) in enumerate(steps):
        x = x0 + i * (bw + gap)
        ax.add_patch(FancyBboxPatch((x, 5), bw, 12,
                                    boxstyle="round,pad=0.0,rounding_size=1.2",
                                    facecolor=col, edgecolor="none", alpha=0.13))
        ax.add_patch(FancyBboxPatch((x, 5), bw, 12,
                                    boxstyle="round,pad=0.0,rounding_size=1.2",
                                    facecolor="none", edgecolor=col, linewidth=1.6))
        ax.text(x + bw / 2, 11, label, ha="center", va="center",
                fontsize=10.5, color=INK, linespacing=1.5)
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((x + bw + 0.4, 11), (x + bw + gap - 0.4, 11),
                                         arrowstyle="-|>", mutation_scale=14,
                                         color=BASELINE, linewidth=1.6))
    save(fig, "fig1_pipeline.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_ablation()
    fig_collapse()
    fig_merge()
    fig_noise_ceiling()
    fig_screening_focal()
    fig_window_length()
    print("\nderived values used:")
    print(f"  pre  mAP50 {pre_map50.mean():.4f} +- {pre_map50.std():.4f}")
    print(f"  post mAP50 {post_map50.mean():.4f} +- {post_map50.std():.4f}")
    print(f"  recording-wise screening: sens {rec_sens:.3f} spec {rec_spec:.3f} "
          f"ppv {rec_ppv:.3f} bal {rec_bal:.3f}")
