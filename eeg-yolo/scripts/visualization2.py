"""
EEG EVENT DETECTION PIPELINE - PART 2: WAVEFORM IMAGES + YOLO LABELS
=====================================================================
FIXES IN THIS VERSION (on top of the channel-localized-box version):

  A. MULTI-CHANNEL BOX MATCHING.
     The CSV "Channel names" field is frequently a SPACE-SEPARATED LIST
     ('C3 T3', 'F7 F8', or the full 19-channel montage) and sometimes uses
     bipolar tokens ('Fp1-A1'). The previous matcher only handled a single
     exact name, so every list fell back to a full-height box (that was the
     source of the ~10k "fallback" boxes). Now each token is split and
     matched, and the box SPANS all matched channel rows:
       - 'C3 T3'  -> tight 2-row box
       - full 19-channel montage -> spans the whole plot (correct, not a
         failure: the event really is on every channel)
       - genuinely unmatched -> full-height fallback (nothing dropped)

  B. NO DOUBLE SUBSAMPLING OF NORMAL.
     Part 1 (loadwindow.py) already subsamples Normal windows via
     NORMAL_KEEP_RATIO. Cutting again here would leave ~1% of Normal.
     NORMAL_SAMPLE_RATIO is now 1.0 (keep everything Part 1 handed us).
     Control the Normal:event balance from Part 1's knob only.

  C. NORMAL = BACKGROUND.
     Normal windows now produce EMPTY label files (no whole-image box).
     YOLO trains fine on label-less images and treats them as negatives,
     which reduces false positives. Real events (SW/SSW) are the only
     boxes the detector learns.
"""

import matplotlib
matplotlib.use("Agg")  # MUST come before importing pyplot. Do not remove.
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import os
import time
import random
import pickle
import numpy as np
from tqdm import tqdm

# =========================
# CONFIG  (edit these)
# =========================

DATA_DIR = "eeg_data"

NUM_WORKERS = 1

GENERATE_WAVEFORMS = True

HEATMAP_MODE     = "none"
HEATMAP_SAMPLE_N = 20

# Part 1 already subsampled Normal (NORMAL_KEEP_RATIO). Keep 1.0 here so we
# don't subsample a second time. Tune the balance from Part 1 only.
NORMAL_SAMPLE_RATIO = 1.0
RANDOM_SEED          = 42

# NOTE: Part 1 now keeps ALL abnormal windows (previously only 30%), so your
# abnormal count is ~3x higher than the run that produced 35/35/29. With 2x
# augmentation on top, abnormal may swamp Normal. Run once, read the printed
# distribution, then consider AUGS_PER_ABNORMAL = 1 or a higher Part 1 ratio.
AUGMENT_ABNORMAL   = True
AUGS_PER_ABNORMAL  = 2
AMP_SCALE_RANGE    = (0.85, 1.15)
NOISE_STD_FRAC     = 0.03

# When True, Normal windows get empty label files (background). When False,
# they get the old whole-image placeholder box.
NORMAL_AS_BACKGROUND = True

MAX_DEBUG = 60

DPI          = 200
WINDOW_SIZE  = (6.4, 6.4)
HEATMAP_SIZE = (6.4, 6.4)
CHANNEL_SPACING = 270
AMPLITUDE_SCALE = 150
WINDOW_SEC      = 10.0
IMG_FORMAT      = "jpg"
JPEG_QUALITY    = 85

# Box height per channel row = CHANNEL_SPACING * this factor.
#
# MUST STAY AT 1.15. Every label currently in yolo_labels/ and yolo_dataset/
# was generated with this value (verified: window_000684, a single-channel C3
# event in a 21-channel file, has h=0.052273 on disk == 1.15/22). It was
# briefly set to 0.14, which matches neither the labels on disk nor the
# geometry: pad = CHANNEL_SPACING * F / 2, so 1.15 gives pad = 155 ~=
# AMPLITUDE_SCALE (150), i.e. the box actually contains the +-1 sigma trace
# excursion it is meant to mark. At 0.14 the pad is 19 units, so a single-
# channel box is ~4 px tall at imgsz 640 and does not cover its own waveform.
# Re-rendering with 0.14 shrinks every single-channel box 8.2x and shows up
# as an unexplained training regression.
CHANNEL_BOX_PAD_FACTOR = 1.15

OUT_IMAGES = "eeg_images"
OUT_HEAT   = "eeg_heatmaps"
OUT_LABELS = "yolo_labels"
OUT_DEBUG  = "debug_visualizations"

COLOR_MAP = {
    "Sharp Wave": "#FF0000", "Spike": "#FF6600", "Spike and Wave": "#FFAA00",
    "Sharp and Slow Wave": "#FF3333", "Low Voltage": "#0066FF",
    "Delta Slow Wave": "#00AA00", "Delta and Theta Wave": "#00CC00",
    "Theta Wave": "#00FF00", "Polyspike": "#FF00FF", "Burst Suppression": "#0088FF",
    "Triphasic Wave": "#FF0088", "Artifacts": "#888888", "Normal": "#CCCCCC",
    "Slow Wave": "#006600", "High Amplitude Slow": "#009900", "Spindle": "#FF9900",
    "K-Complex": "#99FF00", "Sleep Spindle": "#009999",
    "SW": "#00AA00", "SSW": "#FF3333",
}


random.seed(RANDOM_SEED)
_np_rng = np.random.default_rng(RANDOM_SEED)

# =========================
# DATA LOADING
# =========================

def _load_pickle(name):
    with open(os.path.join(DATA_DIR, name), "rb") as f:
        return pickle.load(f)

def load_all():
    return (_load_pickle("X_windows.pkl"),
            _load_pickle("annotations.pkl"),
            _load_pickle("class_mapping.pkl"))

_W = {}
_AUG_X = {}
_AUG_ANN = {}

# after load_all() defs, or just read it once globally
_CLASS_MAP_FOR_DEBUG = _load_pickle("class_mapping.pkl")
# =========================
# ID HELPERS
# =========================

def fname_stub(idx):
    if isinstance(idx, int):
        return f"{idx:06d}"
    return str(idx)

def get_window(idx):
    if isinstance(idx, int):
        return _W["X"][idx]
    return _AUG_X[idx]

def get_ann(idx):
    if isinstance(idx, int):
        return _W["ann"][idx]
    return _AUG_ANN[idx]

# =========================
# WINDOW SELECTION
# =========================

def select_active_indices(annotations):
    event_idx = []
    normal_idx = []

    for i, ann in enumerate(annotations):
        events = ann["events"]
        is_pure_normal = (len(events) == 1 and events[0]["label"] == "Normal")
        if is_pure_normal:
            normal_idx.append(i)
        else:
            event_idx.append(i)

    rng = random.Random(RANDOM_SEED)
    if NORMAL_SAMPLE_RATIO >= 1.0:
        kept_normals = normal_idx
    else:
        kept_normals = [i for i in normal_idx if rng.random() < NORMAL_SAMPLE_RATIO]

    active = sorted(event_idx + kept_normals)

    print(f"↳ Event windows (always kept):     {len(event_idx)}")
    print(f"↳ Normal windows total:             {len(normal_idx)}")
    print(f"↳ Normal windows kept (ratio={NORMAL_SAMPLE_RATIO}): {len(kept_normals)}")
    print(f"↳ Total windows selected (pre-augmentation): {len(active)} / {len(annotations)}")

    return active, event_idx

# =========================
# AUGMENTATION
# =========================

def _augment_window(window):
    w = window.astype(np.float64).copy()
    n_channels = w.shape[0]

    scales = _np_rng.uniform(AMP_SCALE_RANGE[0], AMP_SCALE_RANGE[1], size=(n_channels, 1))
    w = w * scales

    ch_std = w.std(axis=1, keepdims=True)
    ch_std = np.where(ch_std > 0, ch_std, 1.0)
    noise = _np_rng.normal(loc=0.0, scale=NOISE_STD_FRAC * ch_std, size=w.shape)
    w = w + noise

    return w.astype(window.dtype) if np.issubdtype(window.dtype, np.floating) else w.astype(np.float32)

def generate_augmented_windows(event_idx, annotations):
    if not AUGMENT_ABNORMAL or AUGS_PER_ABNORMAL <= 0:
        return []

    print(f"\n🧬 Generating {AUGS_PER_ABNORMAL}x augmented copies for "
          f"{len(event_idx)} abnormal windows...")

    aug_ids = []
    for i in tqdm(event_idx, desc="augmenting"):
        source_window = _W["X"][i]
        source_ann = _W["ann"][i]

        for k in range(1, AUGS_PER_ABNORMAL + 1):
            aug_id = f"aug{i:06d}_{k}"
            _AUG_X[aug_id] = _augment_window(source_window)
            _AUG_ANN[aug_id] = source_ann
            aug_ids.append(aug_id)

    print(f"✓ Created {len(aug_ids)} augmented windows")
    return aug_ids

# =========================
# SIGNAL HELPERS
# =========================

def _scale_signal(sig):
    sig = sig - sig.mean()
    std = sig.std()
    return sig * (AMPLITUDE_SCALE / std) if std > 0 else sig * AMPLITUDE_SCALE

def _zscore_per_channel(window):
    w = window.astype(float)
    mean = w.mean(axis=1, keepdims=True)
    std = w.std(axis=1, keepdims=True)
    safe = np.where(std > 0, std, 1.0)
    z = (w - mean) / safe
    return np.where(std > 0, z, w)

# =========================
# CHANNEL-AWARE BOUNDING BOX GEOMETRY
# =========================
# Mirrors the render layout:
#   channel c is centered at data y = c * CHANNEL_SPACING,
#   axes span ylim = (-CHANNEL_SPACING, n_channels * CHANNEL_SPACING).
# Image / YOLO y counts from the TOP down, so we flip.

def _resolve_channel_indices(event, channel_names):
    """Return the list of channel ROW indices an event touches.

    Handles:
      - single names:            'C3'          -> [i]
      - space-separated lists:   'C3 T3 F8'    -> [i, j, k]
      - bipolar tokens:          'Fp1-A1 ...'  -> matches 'FP1'
    Returns [] for 'Unknown'/'All'/empty or names not present in this EDF."""
    ch_str = event.get("channel")
    if not ch_str or ch_str in ("Unknown", "All"):
        return []
    if not channel_names:
        return []

    upper = [n.strip().upper() for n in channel_names]
    idx = []
    for tok in str(ch_str).split():
        name = tok.split("-")[0].strip().upper()   # 'Fp1-A1' -> 'FP1'
        if name in upper:
            idx.append(upper.index(name))
    return sorted(set(idx))


def _channels_y_bbox(ch_indices, n_channels):
    """YOLO (y_center, height) in 0..1 image fraction spanning the given
    channel rows. Returns None if ch_indices is empty (-> caller falls back
    to full-height)."""
    if not ch_indices or not n_channels:
        return None

    y_min = -CHANNEL_SPACING
    y_max = n_channels * CHANNEL_SPACING
    total = y_max - y_min
    pad = CHANNEL_SPACING * CHANNEL_BOX_PAD_FACTOR / 2.0

    lo_data = min(ch_indices) * CHANNEL_SPACING - pad
    hi_data = max(ch_indices) * CHANNEL_SPACING + pad

    # image y grows downward -> flip data y
    y_top_norm    = 1.0 - (hi_data - y_min) / total
    y_bottom_norm = 1.0 - (lo_data - y_min) / total

    y_center = (y_top_norm + y_bottom_norm) / 2.0
    height   = (y_bottom_norm - y_top_norm)

    height = min(max(height, 0.0), 1.0)
    half = height / 2.0
    y_center = min(max(y_center, half), 1.0 - half)
    return y_center, height

# =========================
# REUSABLE FIGURES
# =========================

def _wave_fig():
    if "wave" not in _W:
        fig, ax = plt.subplots(figsize=WINDOW_SIZE, dpi=DPI)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        _W["wave"] = (fig, ax)
    return _W["wave"]

def _heat_fig(shape):
    if "heat" not in _W:
        fig, ax = plt.subplots(figsize=HEATMAP_SIZE, dpi=DPI)
        im = ax.imshow(np.zeros(shape), aspect="auto", origin="lower",
                       cmap="RdBu_r", interpolation="bilinear")
        fig.colorbar(im, ax=ax, label="Normalized Amplitude (\u03c3)")
        ax.set_xlabel("Time Samples")
        ax.set_ylabel("Channel")
        fig.tight_layout()
        _W["heat"] = (fig, ax, im)
    return _W["heat"]

# =========================
# RENDER FUNCTIONS
# =========================

def _savefig_jpg(fig, path):
    fig.savefig(path, dpi=DPI, format="jpg",
                pil_kwargs={"quality": JPEG_QUALITY, "optimize": True})

def render_waveform(idx):
    window = get_window(idx)
    fig, ax = _wave_fig()
    ax.clear()
    offset = 0.0
    for ch in range(window.shape[0]):
        ax.plot(_scale_signal(window[ch]) + offset, linewidth=0.8, color="black")
        offset += CHANNEL_SPACING
    ax.set_xlim(0, window.shape[1])
    ax.set_ylim(-CHANNEL_SPACING, offset)
    ax.axis("off")
    _savefig_jpg(fig, f"{OUT_IMAGES}/window_{fname_stub(idx)}.{IMG_FORMAT}")

def render_heatmap(idx):
    norm = _zscore_per_channel(get_window(idx))
    fig, ax, im = _heat_fig(norm.shape)
    im.set_data(norm)
    im.set_clim(float(norm.min()), float(norm.max()))
    ax.set_title(f"Window {fname_stub(idx)} - EEG Heatmap")
    _savefig_jpg(fig, f"{OUT_HEAT}/window_{fname_stub(idx)}.{IMG_FORMAT}")
_CLASS_MAP = _load_pickle("class_mapping.pkl")
def render_debug(idx):
    """Debug image draws boxes at the correct channel rows so you can
    visually confirm the localized multi-channel boxes make sense."""
    window = get_window(idx)
    ann = get_ann(idx)
    n_channels = window.shape[0]
    channel_names = ann.get("channel_names", [])
    fig, ax = _wave_fig()
    ax.clear()
    offset = 0.0
    for ch in range(n_channels):
        ax.plot(_scale_signal(window[ch]) + offset, linewidth=0.8, color="black")
        offset += CHANNEL_SPACING

    y_min = -CHANNEL_SPACING
    y_max = n_channels * CHANNEL_SPACING

    for event in ann["events"]:
        if NORMAL_AS_BACKGROUND and event["label"] == "Normal":
            continue
        if event["label"] not in _CLASS_MAP:
                continue
        start = max(0, event["event_start"] - ann["window_start"])
        end = min(WINDOW_SEC, event["event_end"] - ann["window_start"])
        if end <= start:
            continue
        x_start = start * (window.shape[1] / WINDOW_SEC)
        x_width = (end - start) * (window.shape[1] / WINDOW_SEC)
        color = COLOR_MAP.get(event["label"], "#FF0000")

        ch_idx = _resolve_channel_indices(event, channel_names)
        bbox = _channels_y_bbox(ch_idx, n_channels)
        if bbox is not None:
            y_center_norm, height_norm = bbox
            # normalized (top-down) -> data coords for plotting
            y_center_data = y_max - y_center_norm * (y_max - y_min)
            box_h_data = height_norm * (y_max - y_min)
            y_bottom_data = y_center_data - box_h_data / 2
        else:
            y_bottom_data = y_min
            box_h_data = y_max - y_min

        ax.add_patch(Rectangle((x_start, y_bottom_data), x_width, box_h_data,
                               fill=False, edgecolor=color, linewidth=2.0, alpha=0.85))
        ax.text(x_start, y_bottom_data + box_h_data + 5, f"  {event['label']}",
                fontsize=8, color=color, weight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))

    ax.set_xlim(0, window.shape[1])
    ax.set_ylim(-CHANNEL_SPACING, offset)
    ax.axis("off")
    ax.set_title(f"Window {fname_stub(idx)} | {ann['file']} | {len(ann['events'])} event(s)",
                 fontsize=10, weight="bold", pad=8)
    _savefig_jpg(fig, f"{OUT_DEBUG}/window_{fname_stub(idx)}_labeled.{IMG_FORMAT}")

# =========================
# YOLO LABELS  (multi-channel aware, Normal = background)
# =========================

# Boxes narrower than this are dropped as degenerate. 0.01 s = 0.64 px at
# imgsz 640; the 5th-percentile real event is 0.30 s, so nothing genuine is
# affected. Only relevant once time-shifted windows exist, since a shifted
# window boundary can land exactly on an event edge.
MIN_BOX_SEC = 0.01

n_degenerate_dropped = [0]


def generate_yolo_labels(class_map, indices):
    print("\n\U0001F4E6 Generating YOLO labels (multi-channel localized boxes)...")
    n_full_height_fallback = 0
    n_localized = 0
    n_background = 0
    n_degenerate_dropped[0] = 0

    for idx in tqdm(indices, desc="labels"):
        ann = get_ann(idx)
        channel_names = ann.get("channel_names", [])
        n_channels = len(channel_names) if channel_names else None

        lines = []
        for event in ann["events"]:
            # Normal -> background: no box at all.
            if NORMAL_AS_BACKGROUND and event["label"] == "Normal":
                continue
            if event["label"] not in class_map:
                continue

            start_t = max(0, event["event_start"] - ann["window_start"])
            end_t = min(WINDOW_SEC, event["event_end"] - ann["window_start"])
            if end_t <= start_t:
                continue

            # An event whose edge lands almost exactly on the window boundary
            # survives the check above by a few microseconds and then rounds to
            # a zero-width box ("0 0.000000 0.909091 0.000000 0.052273"), which
            # is a degenerate target. MIN_BOX_SEC is 0.01 s = 0.64 px at
            # imgsz 640, far below the narrowest genuine event (5th percentile
            # is 0.30 s), so this only ever removes degenerate boxes.
            if (end_t - start_t) < MIN_BOX_SEC:
                n_degenerate_dropped[0] += 1
                continue

            class_id = class_map.get(event["label"], len(class_map))
            x_center = ((start_t + end_t) / 2) / WINDOW_SEC
            width = (end_t - start_t) / WINDOW_SEC

            # clamp x to [0,1] (events can straddle window edges)
            x_center = min(max(x_center, 0.0), 1.0)
            width = min(max(width, 0.0), 1.0)

            bbox = None
            if n_channels:
                ch_idx = _resolve_channel_indices(event, channel_names)
                bbox = _channels_y_bbox(ch_idx, n_channels)

            if bbox is not None:
                y_center, height = bbox
                n_localized += 1
            else:
                y_center, height = 0.5, 1.0  # genuinely unmatched -> full height
                n_full_height_fallback += 1

            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

        if not lines:
            n_background += 1

        with open(f"{OUT_LABELS}/window_{fname_stub(idx)}.txt", "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

    print(f"\u2713 Generated {len(indices)} YOLO label files in {OUT_LABELS}/")
    print(f"  Channel-localized boxes:       {n_localized}")
    print(f"  Full-height fallback boxes:    {n_full_height_fallback} (channel genuinely unmatched / all-channel)")
    print(f"  Background images (no boxes):  {n_background} (Normal windows)")
    print(f"  Degenerate boxes dropped:      {n_degenerate_dropped[0]} (<{MIN_BOX_SEC}s wide)")

# =========================
# STATISTICS REPORT
# =========================

def generate_statistics_report(active_indices, num_augmented):
    print("\n\U0001F4CA Generating statistics report...")
    report = ["=" * 70, "EEG EVENT DETECTION - PART 2 SUMMARY", "=" * 70, ""]

    counts = {}
    for idx in active_indices:
        for event in get_ann(idx)["events"]:
            counts[event["label"]] = counts.get(event["label"], 0) + 1
    total = sum(counts.values())

    report += ["EVENT DISTRIBUTION (selected/rendered windows only, includes augmented)", "-" * 70,
               f"{'Class':<30} {'Count':>10} {'%':>10}", "-" * 70]
    for label, count in sorted(counts.items(), key=lambda x: x[1], reverse=True):
        pct = 100 * count / total if total else 0
        report.append(f"{label:<30} {count:>10d} {pct:>9.1f}%")
    report += ["-" * 70, f"{'TOTAL':<30} {total:>10d} {100.0:>9.1f}%", ""]
    report += [f"Augmented windows included: {num_augmented}", ""]
    if NORMAL_AS_BACKGROUND:
        report += ["NOTE: Normal windows are background (empty label files); the "
                   "Normal row above counts window content, not boxes.", ""]

    def _n(d):
        return len([f for f in os.listdir(d) if f.endswith((".jpg", ".png", ".txt"))]) if os.path.isdir(d) else 0

    report += ["OUTPUT FILES GENERATED", "-" * 70,
               f"EEG waveform images:     {_n(OUT_IMAGES):>6d}",
               f"Heatmap images:          {_n(OUT_HEAT):>6d}",
               f"YOLO label files:        {_n(OUT_LABELS):>6d}",
               f"Debug visualizations:    {_n(OUT_DEBUG):>6d}", "", "=" * 70]

    text = "\n".join(report)
    print(text)
    with open(os.path.join(DATA_DIR, "part2_report.txt"), "w") as f:
        f.write(text)
    print(f"\n\u2713 Report saved to {DATA_DIR}/part2_report.txt")

# =========================
# DISPATCH
# =========================

def run(render_fn, indices, desc):
    if not indices:
        return
    for i in tqdm(indices, desc=desc):
        render_fn(i)

# =========================
# MAIN
# =========================

def main():
    t0 = time.time()
    print("\n" + "=" * 70)
    print("EEG EVENT DETECTION PIPELINE - PART 2 (MULTI-CHANNEL BOXES)")
    print("=" * 70)

    print("\U0001F4C2 Loading data from Part 1...")
    X, ann, class_map = load_all()

  
    _W["X"], _W["ann"] = X, ann
    n = len(X)
    print(f"\u2713 {n} windows, {len(ann)} annotations, {len(class_map)} classes")

    for d in (OUT_IMAGES, OUT_HEAT, OUT_LABELS, OUT_DEBUG, DATA_DIR):
        os.makedirs(d, exist_ok=True)

    print("\n\U0001F3AF Selecting windows to render (event windows kept in full, "
          "Normal per NORMAL_SAMPLE_RATIO)...")
    active, event_idx = select_active_indices(ann)

    aug_ids = generate_augmented_windows(event_idx, ann)
    active = active + aug_ids

    est_img_size_kb = 240
    est_mb = len(active) * est_img_size_kb / 1024
    print(f"\u21b3 ~{len(active)} images to render (incl. {len(aug_ids)} augmented) "
          f"| heatmaps={HEATMAP_MODE} | est. waveform storage \u2248 {est_mb:.0f} MB")

    if GENERATE_WAVEFORMS:
        print("\n\U0001F3A8 Waveform images...")
        run(render_waveform, active, "waveforms")

    if HEATMAP_MODE == "all":
        print("\n\U0001F525 Heatmaps (all)...")
        run(render_heatmap, active, "heatmaps")
    elif HEATMAP_MODE == "sample" and active:
        k = min(HEATMAP_SAMPLE_N, len(active))
        idx_sample = sorted(set(np.linspace(0, len(active) - 1, k).astype(int)))
        sample = [active[j] for j in idx_sample]
        print(f"\n\U0001F525 Heatmaps (sample of {len(sample)})...")
        run(render_heatmap, sample, "heatmaps")

    debug_idx = [i for i in active
                 if isinstance(i, int)
                 and not (len(ann[i]["events"]) == 1 and ann[i]["events"][0]["label"] == "Normal")][:MAX_DEBUG]
    print(f"\n\U0001F41B Debug visualizations ({len(debug_idx)})...")
    run(render_debug, debug_idx, "debug")

    generate_yolo_labels(class_map, active)
    generate_statistics_report(active, len(aug_ids))

    with open(os.path.join(DATA_DIR, "active_indices.pkl"), "wb") as f:
        pickle.dump(active, f)
    print(f"\n\u2713 Saved selected window ids to {DATA_DIR}/active_indices.pkl "
          f"(Part 3 should split on THESE, not all {n} windows)")

    print(f"\n\u2705 Part 2 complete in {time.time() - t0:.1f}s\n")


if __name__ == "__main__":
    main()