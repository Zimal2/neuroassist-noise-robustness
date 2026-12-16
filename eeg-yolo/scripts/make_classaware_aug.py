"""
CLASS-AWARE TIME-SHIFT AUGMENTATION  (replaces the uniform x2 copy scheme)
=========================================================================
WHY
---
Every augmentation scheme so far used ONE global knob:

    visualization2.AUGS_PER_ABNORMAL = 2        # applied to every window

That is class-BLIND. Spike and Wave (4,208 boxes) got x2 and Polyspike
(115 boxes) also got x2, so the 37:1 imbalance survived augmentation almost
untouched. Augmentation was spent where it was least needed.

WHAT THIS DOES
--------------
Copies per window are driven by the RAREST trainable class present in that
window, so the rare classes get many more copies than the common ones:

    Spike and Wave       4208 boxes   x2
    Delta Slow Wave      3717 boxes   x2
    Sharp and Slow Wave  1838 boxes   x3
    Sharp Wave           1021 boxes   x6
    Polyspike             115 boxes   x8

Resulting box counts (original + copies) go from a 37:1 spread to roughly 12:1.

Copies are TIME-SHIFTED re-cuts (the method validated in
make_timeshift_aug.py), not amplitude+noise duplicates: the signal is re-cut
from the neighbouring windows at a different offset, so each copy is a
genuinely different picture rather than a near-pixel-identical one.

THE THREE CLASS-AWARE CORRECTNESS RULES
---------------------------------------
1. COPY COUNT is set by the rarest class in the window (max over the per-class
   counts). A window holding both Polyspike and Spike and Wave gets x8, because
   the reason to copy it is the Polyspike.

2. IN-FRAME GUARD. A big shift can push the rare event out of the 10 s frame,
   turning an expensive Polyspike copy into a useless background image. Every
   candidate offset is checked: the DRIVING class must retain at least
   MIN_KEEP_FRAC of the overlap it had in the source window, otherwise the
   offset is rejected and another is tried. This is the single most important
   difference from the class-blind version, where 245 of 9,290 copies (2.6%)
   silently became background.

3. DISTINCT OFFSETS. x8 copies need 8 genuinely different crops, so offsets are
   drawn WITHOUT replacement from the feasible range, widened to +-1..3 s
   (the class-blind version used +-1..2 s, too narrow for 8 copies).

Everything else is inherited, not reimplemented:
  - the shifted window's annotation stores the new absolute window_start and
    visualization2's label writer derives box geometry from it, so shifted
    boxes go through the exact same code path as the originals;
  - the event list is the UNION of the source's and its neighbours' events
    re-filtered to the new span, so signal pulled in from a neighbour can never
    contain an unlabelled real event (which would teach the model to suppress
    true positives).

RENDER STYLE
------------
Renders in the **v6 style** (amplitude 70, 6-colour channel cycle) by importing
the constants from render_v6, because the v6 render is what the winning models
are trained on. make_timeshift_aug.py rendered in the OLD v2 style; feeding
those to a v6 model collapses it from mAP50 0.432 to 0.032. The amplitude and
colour cycle are imported rather than copied so they cannot drift.

OUTPUT
------
  eeg_images_v6/window_ca{src:06d}_{k}.jpg
  yolo_labels/window_ca{src:06d}_{k}.txt
  eeg_data/active_indices_v7.pkl   (originals + ca ids)
  eeg_data/ca_annotations.pkl      (per-copy annotations, needed by Part 3)
  debug_classaware/                (verification renders)

Nothing existing is overwritten - the `aug*` and `shift*` files stay untouched,
so every previous run remains reproducible.

Usage:
    python make_classaware_aug.py --verify    # 24 debug pairs + stats, no bulk
    python make_classaware_aug.py             # full generation
"""

import os
import sys
import time
import pickle
import random
import argparse
import numpy as np
import multiprocessing as mp
from collections import Counter, defaultdict
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import visualization2 as v2
import render_v6 as r6

# =========================
# CONFIGURATION
# =========================

DATA_DIR = "eeg_data"
OUT_DEBUG = "debug_classaware"
OUT_IMAGES = r6.OUT_IMAGES          # eeg_images_v6 - v6 render style
OUT_LABELS = v2.OUT_LABELS          # yolo_labels

ACTIVE_OUT = os.path.join(DATA_DIR, "active_indices_v7.pkl")
ANN_OUT = os.path.join(DATA_DIR, "ca_annotations.pkl")

# THE class-aware knob. Copies per window = max over the classes present.
# Values chosen to pull the box-count spread from ~37:1 down to ~12:1 without
# copying any single window so many times that the model just memorises it.
COPIES_PER_CLASS = {
    "Spike and Wave":      2,
    "Delta Slow Wave":     2,
    "Sharp and Slow Wave": 3,
    "Sharp Wave":          6,
    "Polyspike":           8,
}
DEFAULT_COPIES = 2      # any trainable class not named above

# Widened from the +-1..2 s used by the class-blind version: x8 copies need a
# larger pool of distinct offsets to draw from.
MIN_SHIFT_SEC = 1.0
MAX_SHIFT_SEC = 3.0

# In-frame guard: the driving (rarest) class must keep at least this fraction
# of the overlap it had with the SOURCE window, or the offset is rejected.
MIN_KEEP_FRAC = 0.5

# How many candidate offsets to try before giving up on a shift and falling
# back to amplitude+noise for that copy. Generous because an x8 window whose
# rare event sits near a frame edge has roughly half its candidates rejected by
# the guard (shifting one way keeps the event, the other way loses it).
MAX_OFFSET_TRIES = 60

RANDOM_SEED = 42
N_WORKERS = 8

rng = random.Random(RANDOM_SEED)

_CA_X = {}      # id -> shifted window array
_CA_ANN = {}    # id -> annotation


# =========================
# CLASS-AWARE COPY COUNT
# =========================

def trainable_classes(ann, class_map):
    """Trainable (non-Normal, non-pruned) class names present in a window."""
    return {e["label"] for e in ann["events"] if e["label"] in class_map}


def copies_for(classes):
    """Copies for a window = max over the classes it contains, i.e. driven by
    the RAREST class present. A window with Polyspike + Spike and Wave gets 8,
    because the reason to copy it is the Polyspike."""
    if not classes:
        return 0
    return max(COPIES_PER_CLASS.get(c, DEFAULT_COPIES) for c in classes)


def driving_classes(classes):
    """The class(es) that set the copy count. These are the ones the in-frame
    guard must protect - losing a Spike and Wave from an x8 window is fine,
    losing the Polyspike defeats the entire purpose of making the copy."""
    if not classes:
        return set()
    n = copies_for(classes)
    return {c for c in classes
            if COPIES_PER_CLASS.get(c, DEFAULT_COPIES) == n}


# =========================
# NEIGHBOUR INDEX / EVENT POOLING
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


def _overlap(e, start, end):
    """Seconds of `e` inside [start, end)."""
    return max(0.0, min(e["event_end"], end) - max(e["event_start"], start))


# =========================
# SHIFTED WINDOW CONSTRUCTION
# =========================

def _fallback_copy(src, annotations, X, stats, reason):
    """Amplitude+noise copy of the source window. Used when no shift is
    possible. Keeps the rare event in frame by construction, which is why it is
    an acceptable last resort for a rare-class window."""
    stats[reason] += 1
    ann = annotations[src]
    w = v2._augment_window(X[src]).astype(np.float32)
    new_ann = dict(ann)
    new_ann["events"] = [dict(e) for e in ann["events"]]
    new_ann["ca_mode"] = "fallback"
    return w, new_ann


def make_copies(src, n_copies, annotations, X, nb_index, class_map, stats):
    """Build `n_copies` class-aware time-shifted copies of window `src`.

    Offsets are drawn WITHOUT replacement and each is validated by the in-frame
    guard before being accepted, so the driving (rarest) class stays visible in
    every copy. Returns a list of (window_array, annotation)."""
    ann = annotations[src]
    sfreq = float(ann["sfreq"])
    win = X[src]
    n_samples = win.shape[1]

    src_start = ann["window_start"]
    src_end = src_start + v2.WINDOW_SEC

    classes = trainable_classes(ann, class_map)
    driving = driving_classes(classes)

    # ---- what signal is available around this window? ----
    prev = nb_index.get((ann["file"], ann["window_idx"] - 1))
    nxt = nb_index.get((ann["file"], ann["window_idx"] + 1))

    parts, pooled = [], list(ann["events"])
    if prev is not None:
        parts.append(prev)
        pooled += annotations[prev]["events"]
    parts.append(src)
    if nxt is not None:
        parts.append(nxt)
        pooled += annotations[nxt]["events"]
    pooled = _dedupe_events(pooled)

    directions = ([+1] if nxt is not None else []) + ([-1] if prev is not None else [])

    if not directions:
        stats["no_neighbour_windows"] += 1
        return [_fallback_copy(src, annotations, X, stats, "fallback_no_neighbour")
                for _ in range(n_copies)]

    arrays = [X[p] for p in parts]
    if len({a.shape[0] for a in arrays}) != 1:
        # Different channel counts inside one file should be impossible; fall
        # back rather than build a corrupt image.
        return [_fallback_copy(src, annotations, X, stats, "fallback_shape_mismatch")
                for _ in range(n_copies)]

    buf = np.concatenate(arrays, axis=1)
    base_offset = X[parts[0]].shape[1] if prev is not None else 0

    # ---- candidate offsets, without replacement, deterministic per window ----
    min_d = int(round(MIN_SHIFT_SEC * sfreq))
    max_d = int(round(MAX_SHIFT_SEC * sfreq))
    candidates = [s * d for s in directions for d in range(min_d, max_d + 1)]
    # Per-window deterministic shuffle. Seeded arithmetically rather than by
    # hash() so it is reproducible across processes and Python versions.
    random.Random(RANDOM_SEED * 1000003 + src).shuffle(candidates)

    # Baseline: how much of each DRIVING class was visible in the source window.
    # The guard measures retention against this, not against the event's full
    # length, because an event may already be clipped by the source's own edge.
    src_keep = {
        c: max((_overlap(e, src_start, src_end)
                for e in ann["events"] if e["label"] == c), default=0.0)
        for c in driving
    }

    out = []
    tried = 0
    for d in candidates:
        if len(out) >= n_copies or tried >= MAX_OFFSET_TRIES:
            break
        tried += 1

        start = base_offset + d
        if start < 0 or start + n_samples > buf.shape[1]:
            continue

        new_start = src_start + d / sfreq
        new_end = new_start + v2.WINDOW_SEC

        events = [e for e in pooled
                  if e["event_start"] < new_end and e["event_end"] > new_start]

        # ---- IN-FRAME GUARD (class-aware) ----
        # Every driving class must still be present AND retain at least
        # MIN_KEEP_FRAC of the overlap it had in the source window.
        ok = True
        for c, src_best in src_keep.items():
            if src_best <= 0:
                continue
            new_best = max((_overlap(e, new_start, new_end)
                            for e in events if e["label"] == c), default=0.0)
            if new_best < MIN_KEEP_FRAC * src_best:
                ok = False
                break
        if not ok:
            stats["offset_rejected_guard"] += 1
            continue

        new_ann = dict(ann)
        new_ann["window_start"] = new_start
        new_ann["window_end"] = new_end
        new_ann["events"] = events
        new_ann["shift_sec"] = d / sfreq
        new_ann["shift_source"] = src
        new_ann["ca_mode"] = "shift"

        out.append((buf[:, start:start + n_samples].astype(np.float32), new_ann))
        stats["shifted"] += 1
        stats["shift_secs"].append(abs(d / sfreq))

    # Not enough valid shifts (heavily constrained window) -> top up with
    # amplitude+noise rather than under-representing the rare class.
    while len(out) < n_copies:
        out.append(_fallback_copy(src, annotations, X, stats, "fallback_guard_exhausted"))

    return out


# =========================
# RENDER  (v6 style, parallel)
# =========================

_DATA = {}
_FIG = {}


def _fig():
    if "f" not in _FIG:
        fig, ax = plt.subplots(figsize=r6.WINDOW_SIZE, dpi=r6.DPI)
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        _FIG["f"] = (fig, ax)
    return _FIG["f"]


def render_one(cid):
    """Render one copy in the v6 style. Runs inside a forked worker."""
    window = _DATA["X"][cid]
    fig, ax = _fig()
    ax.clear()
    offset = 0.0
    for ch in range(window.shape[0]):
        # r6._scale_signal applies AMPLITUDE_SCALE=70; colours cycle so
        # adjacent channels always differ. Imported, never re-declared.
        ax.plot(r6._scale_signal(window[ch]) + offset,
                linewidth=r6.LINEWIDTH,
                color=r6.CHANNEL_COLORS[ch % len(r6.CHANNEL_COLORS)])
        offset += r6.CHANNEL_SPACING
    ax.set_xlim(0, window.shape[1])
    ax.set_ylim(-r6.CHANNEL_SPACING, offset)
    ax.axis("off")
    fig.savefig(f"{OUT_IMAGES}/window_{cid}.{r6.IMG_FORMAT}",
                dpi=r6.DPI, format="jpg",
                pil_kwargs={"quality": r6.JPEG_QUALITY, "optimize": True})
    return cid


# =========================
# DEBUG RENDER
# =========================

def render_debug_pair(src, cid, X, annotations, class_map, out_dir):
    """Source vs copy, side by side, with boxes drawn at v6 amplitude so the
    geometry can be checked by eye before committing to a full run."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 10), dpi=90)

    for ax, (ann, win, tag) in zip(axes, [
        (annotations[src], X[src], f"SOURCE window_{src:06d}"),
        (_CA_ANN[cid], _CA_X[cid], f"COPY {cid}"),
    ]):
        n_ch = win.shape[0]
        offset = 0.0
        for ch in range(n_ch):
            ax.plot(r6._scale_signal(win[ch]) + offset, linewidth=0.6,
                    color=r6.CHANNEL_COLORS[ch % len(r6.CHANNEL_COLORS)])
            offset += r6.CHANNEL_SPACING

        y_min = -r6.CHANNEL_SPACING
        y_max = n_ch * r6.CHANNEL_SPACING

        for e in ann["events"]:
            if e["label"] not in class_map:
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
        ax.set_ylim(-r6.CHANNEL_SPACING, offset)
        ax.axis("off")
        ax.set_title(tag, fontsize=11, weight="bold")

    a = _CA_ANN[cid]
    sh = a.get("shift_sec")
    axes[1].set_title(
        f"COPY {cid}  shift={sh:+.2f}s" if sh is not None
        else f"COPY {cid}  FALLBACK (amp+noise)", fontsize=11, weight="bold")

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"pair_{src:06d}_{cid}.jpg"),
                dpi=90, format="jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


# =========================
# REPORTING
# =========================

def report_balance(annotations, full_plan, class_map, actual_ids=None):
    """Box counts per class under each augmentation scheme - the whole point of
    this script, so print it rather than assume it.

    Always projected from the FULL plan, never from whatever subset was
    generated: in --verify mode only a dozen windows are built, so counting the
    copies actually made would compare a 12-window sample against the whole
    dataset and report a meaningless ratio."""
    before = Counter()
    for a in annotations:
        for e in a["events"]:
            if e["label"] in class_map:
                before[e["label"]] += 1

    # Projected: each copy of a window carries that window's boxes again.
    # (Slightly conservative - a shifted copy can also pull in extra boxes from
    # a neighbouring window, which only helps.)
    uniform, aware = Counter(), Counter()
    for src, n, _cs in full_plan:
        box = Counter(e["label"] for e in annotations[src]["events"]
                      if e["label"] in class_map)
        for c, k in box.items():
            uniform[c] += 2 * k     # the old class-blind scheme
            aware[c] += n * k       # class-aware

    def spread(d):
        vals = [v for v in d.values() if v > 0]
        return max(vals) / min(vals) if vals else 0

    old_tot = {c: before[c] + uniform[c] for c in class_map}
    new_tot = {c: before[c] + aware[c] for c in class_map}

    print("\n" + "=" * 78)
    print("CLASS BALANCE  (boxes available to training, projected)")
    print("=" * 78)
    print(f"{'class':<24}{'original':>10}{'uniform x2':>12}"
          f"{'class-aware':>13}{'copies/win':>12}")
    print("-" * 78)
    for c in sorted(class_map, key=lambda k: class_map[k]):
        print(f"{c:<24}{before[c]:>10}{old_tot[c]:>12}{new_tot[c]:>13}"
              f"{COPIES_PER_CLASS.get(c, DEFAULT_COPIES):>12}")
    print("-" * 78)
    print(f"imbalance ratio (max:min)   original {spread(before):>5.1f}:1   "
          f"uniform x2 {spread(old_tot):>5.1f}:1   "
          f"class-aware {spread(new_tot):>5.1f}:1")

    if actual_ids is not None:
        actual = Counter()
        for cid in actual_ids:
            for e in _CA_ANN[cid]["events"]:
                if e["label"] in class_map:
                    actual[e["label"]] += 1
        print("-" * 78)
        print("ACTUAL boxes added (includes events pulled in from neighbours):")
        for c in sorted(class_map, key=lambda k: class_map[k]):
            print(f"  {c:<24}{actual[c]:>8}  -> total {before[c] + actual[c]}")
    print("=" * 78)


# =========================
# MAIN
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true",
                    help="stats + 24 debug pairs, no bulk generation")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 78)
    print("CLASS-AWARE TIME-SHIFT AUGMENTATION"
          + ("  [VERIFY]" if args.verify else ""))
    print(f"  copies per class : {COPIES_PER_CLASS}")
    print(f"  shift range      : +-{MIN_SHIFT_SEC}..{MAX_SHIFT_SEC} s, "
          f"without replacement")
    print(f"  in-frame guard   : driving class keeps >= {MIN_KEEP_FRAC:.0%} "
          f"of source overlap")
    print(f"  render style     : v6 (amplitude {r6.AMPLITUDE_SCALE}, "
          f"{len(r6.CHANNEL_COLORS)}-colour) -> {OUT_IMAGES}/")
    print("=" * 78)

    print("\nLoading Part 1 data (X_windows.pkl is ~6 GB, takes a minute)...")
    X, annotations, class_map = v2.load_all()
    v2._W["X"], v2._W["ann"] = X, annotations
    print(f"  {len(X)} windows, {len(class_map)} classes")

    nb_index = build_neighbour_index(annotations)

    # ---- class-aware plan ----
    plan = []
    for i, a in enumerate(annotations):
        cs = trainable_classes(a, class_map)
        n = copies_for(cs)
        if n:
            plan.append((i, n, cs))

    total = sum(n for _, n, _ in plan)
    print(f"  {len(plan)} abnormal windows -> {total} copies "
          f"(uniform x2 would be {len(plan) * 2})")

    full_plan = plan      # keep the whole plan for the projection below

    if args.verify:
        # Prefer rare-class windows for the debug sample - those are the ones
        # the in-frame guard exists for.
        rare = [p for p in plan if p[2] & {"Polyspike", "Sharp Wave"}]
        plan = (rare[:8] + plan[:4])[:12]
        print(f"  VERIFY: sampling {len(plan)} windows "
              f"({len(rare[:8])} rare-class)")

    stats = Counter()
    stats["shift_secs"] = []

    print("\nBuilding copies...")
    ca_ids = []
    for src, n, _cs in tqdm(plan, desc="windows"):
        for k, (w, a) in enumerate(
                make_copies(src, n, annotations, X, nb_index, class_map, stats), 1):
            cid = f"ca{src:06d}_{k}"
            _CA_X[cid] = w
            _CA_ANN[cid] = a
            ca_ids.append(cid)

    secs = stats.pop("shift_secs")
    print(f"\n  time-shifted copies      : {stats['shifted']}")
    print(f"  fallback: no neighbour   : {stats['fallback_no_neighbour']}")
    print(f"  fallback: guard exhausted: {stats['fallback_guard_exhausted']}")
    print(f"  fallback: shape mismatch : {stats['fallback_shape_mismatch']}")
    print(f"  offsets rejected by guard: {stats['offset_rejected_guard']}")
    if secs:
        a = np.array(secs)
        print(f"  |shift| sec              : min {a.min():.2f} "
              f"med {np.median(a):.2f} max {a.max():.2f}")

    # The class-blind version silently turned 2.6% of copies into background.
    # The guard should make this exactly zero for driving classes.
    n_bg = sum(1 for cid in ca_ids
               if not trainable_classes(_CA_ANN[cid], class_map))
    print(f"  copies that lost ALL events: {n_bg} "
          f"({'GUARD OK' if n_bg == 0 else 'INVESTIGATE'})")

    report_balance(annotations, full_plan, class_map,
                   actual_ids=None if args.verify else ca_ids)

    if args.verify:
        os.makedirs(OUT_DEBUG, exist_ok=True)
        print(f"\nRendering {len(ca_ids)} debug pairs -> {OUT_DEBUG}/ ...")
        for cid in tqdm(ca_ids, desc="debug"):
            render_debug_pair(_CA_ANN[cid].get("shift_source",
                                               int(cid[2:8])),
                              cid, X, annotations, class_map, OUT_DEBUG)
        print(f"\nVERIFY done in {time.time() - t0:.0f}s. Inspect "
              f"{OUT_DEBUG}/ then re-run without --verify.")
        return

    # ---- render in parallel (v6 style) ----
    os.makedirs(OUT_IMAGES, exist_ok=True)
    os.makedirs(OUT_LABELS, exist_ok=True)
    _DATA["X"] = _CA_X
    print(f"\nRendering {len(ca_ids)} images with {N_WORKERS} workers "
          f"-> {OUT_IMAGES}/ ...")
    ctx = mp.get_context("fork")   # copy-on-write shares the signal
    with ctx.Pool(N_WORKERS) as pool:
        for _ in tqdm(pool.imap_unordered(render_one, ca_ids, chunksize=32),
                      total=len(ca_ids), desc="render"):
            pass

    # ---- labels: same writer as Part 2, so geometry cannot drift ----
    v2._AUG_ANN.update(_CA_ANN)
    v2.generate_yolo_labels(class_map, ca_ids)

    # ---- ids + annotations for Part 3 ----
    active_v7 = list(range(len(annotations))) + ca_ids
    with open(ACTIVE_OUT, "wb") as f:
        pickle.dump(active_v7, f)
    print(f"\nSaved {len(active_v7)} ids to {ACTIVE_OUT}")

    with open(ANN_OUT, "wb") as f:
        pickle.dump(_CA_ANN, f)
    print(f"Saved {len(_CA_ANN)} copy annotations to {ANN_OUT}")

    print(f"\nComplete in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
