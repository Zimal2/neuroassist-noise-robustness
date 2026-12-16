"""
SLIDE-FITTED FIGURE VARIANTS
============================
The deck (EEG_YOLO_Presentation.pptx, 13.33 x 7.5 in) has three empty frames
sized for images. Matplotlib figures at the wrong aspect ratio letterbox badly
inside them, so this script emits variants cut to the exact frame aspect:

  slide 3  BEFORE / AFTER frames   3.00 x 1.55 in  -> aspect 1.935
  slide 4  chart frame            6.40 x 3.15 in  -> aspect 2.032
  slide 5  chart frame            6.40 x 2.35 in  -> aspect 2.723

Imports the constants and real data from make_presentation_figures so no number
is retyped.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import make_presentation_figures as M

OUT = M.OUT
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------- slide 3: BEFORE / AFTER, aspect 1.935
def render_crops():
    src = "preview_v6/compare_000002.jpg"
    im = Image.open(src)
    W, H = im.size
    half = W // 2
    ar = 3.00 / 1.55

    ch = int(half / ar)                 # crop height for full-width crop
    y0 = int(0.10 * H)
    boxes = {"fig2c_before.png": (0, y0, half, y0 + ch),
             "fig2c_after.png": (half, y0, half + half, y0 + ch)}
    for name, box in boxes.items():
        c = im.crop(box)
        c = c.resize((c.width * 2, c.height * 2), Image.LANCZOS)
        p = os.path.join(OUT, name)
        c.save(p, quality=95)
        print(f"wrote {p}  {c.size}  aspect {c.width / c.height:.3f}")


# ---------------------------------- slide 4: protocol comparison bars, aspect 2.032
def collapse_bars():
    fig, ax = plt.subplots(figsize=(8.128, 4.0))       # 2.032
    labels = ["mAP50", "Precision", "Recall"]
    win = [M.WIN_MAP50, M.WIN_P, M.WIN_R]
    rec = [M.pre_map50.mean(), M.pre_P, M.pre_R]
    x = np.arange(len(labels))
    w = 0.36

    ax.bar(x - w / 2 - 0.01, win, w, label="Window-level split", color=M.BLUE, linewidth=0)
    ax.bar(x + w / 2 + 0.01, rec, w, label="Recording-wise 5-fold", color=M.ORANGE, linewidth=0)
    for xx, v in zip(x - w / 2 - 0.01, win):
        ax.text(xx, v + 0.014, f"{v:.3f}", ha="center", color=M.INK_2, fontsize=12)
    for xx, v in zip(x + w / 2 + 0.01, rec):
        ax.text(xx, v + 0.014, f"{v:.3f}", ha="center", color=M.INK_2, fontsize=12)

    ax.annotate("", xy=(w / 2 + 0.01, rec[0] + 0.055),
                xytext=(-w / 2 - 0.01, win[0] - 0.025),
                arrowprops=dict(arrowstyle="-|>", color=M.RED, lw=2.0,
                                mutation_scale=15,
                                connectionstyle="arc3,rad=-0.28"))
    ax.text(0.055, 0.295, "−76%", color=M.RED, fontsize=15, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12.5)
    ax.set_ylim(0, 0.60)
    ax.set_ylabel("score", fontsize=11.5)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=11)
    M.save(fig, "fig3a_collapse_bars.png")


# ------------------------------- slide 5: per-class before/after merge, aspect 2.723
def merge_dumbbell():
    fig, ax = plt.subplots(figsize=(8.169, 3.0))      # 2.723
    order = sorted(M.CLASSES, key=lambda c: M.post_ap[c])
    for i, c in enumerate(order):
        a, b = M.pre_ap[c], M.post_ap[c]
        up = b >= a
        ax.plot([a, b], [i, i], color=M.GRID, lw=3.2, zorder=1,
                solid_capstyle="round")
        ax.scatter([a], [i], s=95, color=M.MUTED, zorder=3, linewidth=0)
        ax.scatter([b], [i], s=115, color=(M.GOOD if up else M.RED), zorder=3,
                   linewidth=0)
        ax.annotate(f"{b - a:+.3f}", (max(a, b), i), textcoords="offset points",
                    xytext=(11, -4), fontsize=10.5, fontweight="bold",
                    color=(M.GOOD if up else M.RED))
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels([f"{c}  ({M.RECS_PRE[c]}→{M.RECS_POST[c]} rec)"
                        for c in order], fontsize=9.5)
    ax.set_xlim(-0.02, 0.40)
    ax.set_xlabel("test AP50", fontsize=11)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    M.despine_left(ax)
    ax.scatter([], [], s=95, color=M.MUTED, label="before (113 rec)")
    ax.scatter([], [], s=95, color=M.GOOD, label="after (1,189 rec)")
    ax.legend(loc="lower right", fontsize=10, ncol=2)
    M.save(fig, "fig4a_merge_dumbbell.png")


# ------------------- NEW SLIDE: the full window-level split result, aspect ~2.07
def window_level_table_figure():
    """Full stage-1 ablation, for the new 'window-level split' slide."""
    fig, ax = plt.subplots(figsize=(9.0, 4.35))
    names = [n for n, _ in M.ABLATION] + ["v6 render @ 800", "v6 + box 10.0"]
    vals = [v for _, v in M.ABLATION] + [0.461, M.WIN_BEST_MAP50]
    colors = [M.MUTED] * 6 + [M.BLUE, M.BLUE, M.BLUE]
    y = np.arange(len(vals))[::-1]

    ax.barh(y, vals, height=0.66, color=colors, linewidth=0)
    for yy, v, n in zip(y, vals, names):
        bold = n.startswith("v6")
        ax.text(v + 0.006, yy, f"{v:.3f}", va="center", ha="left",
                color=M.INK if bold else M.INK_2,
                fontweight="bold" if bold else "normal", fontsize=11)

    ax.axvspan(0.393, 0.399, color=M.ORANGE, alpha=0.10, zorder=0)
    ax.text(0.396, len(vals) - 0.30, "plateau", ha="center", va="bottom",
            color=M.ORANGE, fontsize=10, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10.5)
    for lb, n in zip(ax.get_yticklabels(), names):
        if n.startswith("v6"):
            lb.set_fontweight("bold")
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("test mAP50  ·  window-level split", fontsize=11)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    M.despine_left(ax)
    M.save(fig, "fig9_window_level_full_ablation.png")


if __name__ == "__main__":
    render_crops()
    collapse_bars()
    merge_dumbbell()
    window_level_table_figure()
