"""
VALIDATE THE TIME-SHIFT AUGMENTATION BEFORE SPENDING 3.5 h TRAINING ON IT
=========================================================================
Checks that the generated `shift*` images and labels are actually correct, so
a subtle geometry bug doesn't cost a full training run to discover.

Checks performed:
  1. Every expected image and label file exists and is non-empty.
  2. All box coordinates are inside [0, 1] and have positive width/height.
  3. Boxes ACTUALLY MOVED by the recorded shift. For each shifted copy that
     kept the same event, x_center should differ from the source by
     -shift_sec/10 (a window starting shift_sec later puts the same absolute
     event that much earlier in frame). This is the check that would catch a
     sign error or an unmoved box - the failure mode that looks fine in
     aggregate statistics but teaches the model wrong localisation.
  4. Class distribution of the shift set vs the old aug set, so we can see
     whether shifting has quietly starved a class.
  5. How many copies became pure background (shifted off all events).

Exits non-zero if any hard check fails.
"""

import os
import re
import glob
import pickle
import numpy as np
from collections import Counter

IMG_DIR = "eeg_images"
LBL_DIR = "yolo_labels"
WINDOW_SEC = 10.0

FAIL = []
WARN = []


def hard(cond, msg):
    if not cond:
        FAIL.append(msg)
    return cond


def soft(cond, msg):
    if not cond:
        WARN.append(msg)
    return cond


def read_label(path):
    rows = []
    if not os.path.exists(path):
        return None
    for line in open(path):
        p = line.split()
        if len(p) != 5:
            continue
        rows.append((int(p[0]), *[float(x) for x in p[1:]]))
    return rows


def main():
    print("=" * 74)
    print("TIME-SHIFT AUGMENTATION VALIDATION")
    print("=" * 74)

    with open("eeg_data/class_mapping.pkl", "rb") as f:
        class_map = pickle.load(f)
    id2name = {v: k for k, v in class_map.items()}

    with open("eeg_data/shift_annotations.pkl", "rb") as f:
        shift_ann = pickle.load(f)
    with open("eeg_data/active_indices_v4.pkl", "rb") as f:
        active_v4 = pickle.load(f)

    shift_ids = [i for i in active_v4 if isinstance(i, str)]
    print(f"shift ids in active_indices_v4 : {len(shift_ids)}")
    print(f"shift annotations              : {len(shift_ann)}")
    hard(len(shift_ids) == len(shift_ann),
         f"id/annotation count mismatch: {len(shift_ids)} vs {len(shift_ann)}")

    # ---- 1. files exist ----
    missing_img = missing_lbl = 0
    for sid in shift_ids:
        if not os.path.exists(f"{IMG_DIR}/window_{sid}.jpg"):
            missing_img += 1
        if not os.path.exists(f"{LBL_DIR}/window_{sid}.txt"):
            missing_lbl += 1
    print(f"\n[1] missing images {missing_img} | missing labels {missing_lbl}")
    hard(missing_img == 0, f"{missing_img} shift images missing")
    hard(missing_lbl == 0, f"{missing_lbl} shift label files missing")

    # ---- 2. geometry sane ----
    bad_range = 0
    n_boxes = 0
    n_background = 0
    cls_counts = Counter()
    for sid in shift_ids:
        rows = read_label(f"{LBL_DIR}/window_{sid}.txt")
        if rows is None:
            continue
        if not rows:
            n_background += 1
        for c, xc, yc, w, h in rows:
            n_boxes += 1
            cls_counts[id2name.get(c, f"?{c}")] += 1
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
                bad_range += 1
            if xc - w / 2 < -1e-6 or xc + w / 2 > 1 + 1e-6:
                bad_range += 1
    print(f"[2] boxes {n_boxes} | out-of-range {bad_range} | "
          f"background copies {n_background} ({100*n_background/max(1,len(shift_ids)):.1f}%)")
    hard(bad_range == 0, f"{bad_range} boxes have invalid coordinates")
    soft(n_background / max(1, len(shift_ids)) < 0.25,
         f"{100*n_background/max(1,len(shift_ids)):.1f}% of shifted copies became "
         f"background - shifting may be too aggressive")

    # ---- 3. boxes actually moved by the right amount ----
    print("\n[3] verifying boxes moved by the recorded shift...")
    checked = 0
    mismatched = 0
    worst = 0.0
    for sid, ann in shift_ann.items():
        shift = ann.get("shift_sec")
        if shift is None:      # amplitude+noise fallback, nothing should move
            continue
        src = ann["shift_source"]
        src_rows = read_label(f"{LBL_DIR}/window_{src:06d}.txt")
        dst_rows = read_label(f"{LBL_DIR}/window_{sid}.txt")
        if not src_rows or not dst_rows:
            continue
        # Only boxes that are unclipped in BOTH frames can be compared by
        # (center, width). A box touching a frame edge has been truncated by
        # the window boundary, so shifting legitimately changes its width:
        # an event clipped at the source's left edge becomes wider once the
        # shift reveals the rest of it, and an unclipped box can become
        # narrower if the shift pushes it past the destination's right edge.
        # Comparing those by width finds no candidate and reports a false
        # mismatch - which is exactly what the first version of this check did.
        EPS = 1e-3
        for c, xc, yc, w, h in src_rows:
            src_l, src_r = xc - w / 2, xc + w / 2
            if src_l <= EPS or src_r >= 1 - EPS:
                continue                      # clipped in the source frame
            exp_c = xc - shift / WINDOW_SEC
            exp_l, exp_r = exp_c - w / 2, exp_c + w / 2
            if exp_l <= EPS or exp_r >= 1 - EPS:
                continue                      # would clip in the destination
            cand = [r for r in dst_rows
                    if r[0] == c and abs(r[3] - w) < 1e-3]
            if not cand:
                continue
            err = min(abs(r[1] - exp_c) for r in cand)
            checked += 1
            worst = max(worst, err)
            if err > 0.01:        # 1% of frame = 0.1 s tolerance
                mismatched += 1
    print(f"    boxes checked {checked} | mismatched {mismatched} | "
          f"worst error {worst:.4f} ({worst*WINDOW_SEC:.3f} s)")
    hard(checked > 100, f"only {checked} boxes could be checked - too few to trust")
    hard(mismatched == 0,
         f"{mismatched}/{checked} boxes did not move by the recorded shift")

    # ---- 4. class distribution vs the old aug set ----
    aug_counts = Counter()
    for p in glob.glob(f"{LBL_DIR}/window_aug*.txt"):
        for c, *_ in (read_label(p) or []):
            aug_counts[id2name.get(c, f"?{c}")] += 1
    print("\n[4] boxes per class - old amplitude+noise set vs new time-shift set")
    print(f"    {'class':<24}{'aug':>10}{'shift':>10}{'delta':>10}")
    for name in sorted(set(aug_counts) | set(cls_counts)):
        a, s = aug_counts[name], cls_counts[name]
        print(f"    {name:<24}{a:>10}{s:>10}{s-a:>+10}")
        if a > 100:
            soft(s >= 0.6 * a,
                 f"class {name} dropped from {a} to {s} boxes in the shift set")

    # ---- verdict ----
    print("\n" + "=" * 74)
    for w in WARN:
        print(f"WARN  {w}")
    for f in FAIL:
        print(f"FAIL  {f}")
    if FAIL:
        print(f"\n{len(FAIL)} HARD CHECK(S) FAILED - do not train on this data.")
        raise SystemExit(1)
    print("ALL HARD CHECKS PASSED" + (f" ({len(WARN)} warning(s))" if WARN else ""))
    print("=" * 74)


if __name__ == "__main__":
    main()
