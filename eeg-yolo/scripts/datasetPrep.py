"""
EEG EVENT DETECTION PIPELINE - PART 3: DATASET PREPARATION FOR YOLO
===================================================================
Changes from the previous version:

  1. HANDLES AUGMENTED WINDOW IDS.
     Part 2 now saves active_indices.pkl as a MIXED list of int (original
     window index) and str ("aug003214_1" style) ids. This version parses
     both correctly - an aug id's annotation/source file is looked up via
     its embedded source index, since an augmented copy has identical
     events/timing/file identity to the window it was derived from.

  2. SUBJECT-BASED (FILE-BASED) SPLIT, not random per-window split.
     Windows from the same EDF file are now assigned to exactly ONE of
     train/val/test - this matches the NeuroAssist paper's leakage-prevention
     method. Augmented copies are grouped with their SOURCE file, so an
     augmented variant of a window can never land in a different split than
     its original - otherwise that would leak the same patient/moment
     across the train/test boundary through the back door.
"""

import os
import re
import sys
import json
import shutil
import pickle
import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# =========================
# CONFIGURATION
# =========================

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Which dataset variant to build. Pass as argv[1]:
#   v2 -> train = originals + amplitude+noise copies      (19,235)
#   v3 -> train = ORIGINAL windows only                   (12,735)
#   v4 -> train = originals + TIME-SHIFTED copies         (19,235)
#   v5 -> train = originals + BOTH copy sets              (25,735)
# ALL variants keep val/test as ORIGINAL windows only, and those splits are
# byte-identical across variants, so every run is directly comparable. The
# original yolo_dataset/ is never touched, so train_yolov8s-7 stays reproducible.
#
# v5 rationale: on test, v2's amplitude copies and v4's time-shift copies came
# out level overall but helped DIFFERENT classes - shift gained on Delta Slow
# Wave (+0.050) while amplitude held Sharp Wave and Sharp and Slow (+0.045 each).
# They are different data, not competing methods, so v5 uses both.
#   v6 -> SAME ids as v2, but images re-rendered with non-overlapping,
#         colour-coded traces (eeg_images_v6/). Labels are identical.
#   v7 -> v6 render + CLASS-AWARE augmentation (make_classaware_aug.py): copies
#         per window driven by the rarest class present (x2 common .. x8
#         Polyspike) instead of a uniform x2. Intended to be used with
#         --fold for patient-wise cross-validation.
VARIANTS = ("v2", "v3", "v4", "v5", "v6", "v7")

# Usage:
#   python datasetPrep.py v6              window-level split (the old behaviour)
#   python datasetPrep.py v7 --fold 0     patient-wise CV, fold 0 of 5
VARIANT = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "v2"
if VARIANT not in VARIANTS:
    raise SystemExit(f"Unknown variant {VARIANT!r} - expected one of {VARIANTS}")

N_FOLDS = 5
FOLD = None
if "--fold" in sys.argv:
    FOLD = int(sys.argv[sys.argv.index("--fold") + 1])
    if not 0 <= FOLD < N_FOLDS:
        raise SystemExit(f"--fold must be 0..{N_FOLDS - 1}")

DATASET_ROOT = (f"yolo_dataset_{VARIANT}_fold{FOLD}" if FOLD is not None
                else f"yolo_dataset_{VARIANT}")

# v6/v7 point at the re-rendered images. Box geometry depends on CHANNEL_SPACING
# and CHANNEL_BOX_PAD_FACTOR, neither of which changed, so the SAME labels
# apply - which is what makes v6-vs-v2 a single-variable ablation.
IMAGE_SOURCE = "eeg_images_v6" if VARIANT in ("v6", "v7") else "eeg_images"
LABEL_SOURCE = "yolo_labels"
IMG_FORMAT = "jpg"   # must match IMG_FORMAT used in Part 2

# "symlink" or "copy".
# The images are 14 GB and the disk is at 89% (50 GB free), so a second full
# copy is both wasteful and slow. Symlinks are near-instant, cost ~0 bytes,
# and Ultralytics reads through them transparently (it derives label paths by
# string-replacing /images/ -> /labels/, which symlinks don't disturb).
# Labels are tiny (56 MB total) so they are always real copies.
LINK_MODE = "symlink"

RANDOM_SEED = 42

# Augmented copies differ from their source only by +-15% amplitude and 3%
# noise, and are downscaled 1280 -> 640 before the model ever sees them, so
# they are close to pixel-identical to the window they came from. Keeping them
# in train is intentional (they exist to lift the under-represented abnormal
# classes). Keeping them in val/test is not: it would report mAP over ~1,400
# near-duplicates of ~700 real windows, which inflates the apparent sample
# size and is the kind of thing a reviewer flags. When True, val and test
# contain ORIGINAL windows only; train keeps originals + augmented.
AUGMENTED_IN_TRAIN_ONLY = True

# v3 additionally strips the augmented copies from TRAIN.
#
# Rationale: the model peaks at epoch 9-14 of 50 and then memorizes - train
# losses keep falling while val box loss RISES. The 6,500 copies make the model
# see each of 3,250 abnormal windows 3x in images that are near-identical after
# the 1280 -> 640 downscale, which is a prime memorization driver.
#
# This is a DIFFERENT axis from the failed train_yolov8s-6 run: that one
# disabled Ultralytics-level aug (translate/scale/mosaic=0) while these copies
# were still present. Ultralytics-level aug stays ON here.
# v4 keeps copies in train, but they are the TIME-SHIFTED ones from
# make_timeshift_aug.py rather than the amplitude+noise ones.
INCLUDE_AUGMENTED_IN_TRAIN = (VARIANT in ("v2", "v4", "v5", "v6", "v7"))

# =========================
# LOAD DATA
# =========================

print("\U0001F4C2 Loading class mapping and annotations...")

with open("eeg_data/class_mapping.pkl", "rb") as f:
    CLASS_MAP = pickle.load(f)

with open("eeg_data/annotations.pkl", "rb") as f:
    annotations = pickle.load(f)

# Shifted windows have their OWN annotations - a different window_start and a
# re-filtered event list that can include events pulled in from a neighbouring
# window - so unlike the amplitude+noise copies they cannot inherit the source
# window's annotation. Needed by v4 and v5.
SHIFT_ANN = {}
if VARIANT in ("v4", "v5"):
    with open("eeg_data/shift_annotations.pkl", "rb") as f:
        SHIFT_ANN = pickle.load(f)
    print(f"✓ Loaded {len(SHIFT_ANN)} time-shifted annotations")

# Class-aware copies are time-shifted too, so like the v4/v5 shift copies they
# carry their OWN annotation (new window_start, event list re-filtered to the
# new span). Merged into the same lookup so get_ann() stays a single path.
if VARIANT == "v7":
    with open("eeg_data/ca_annotations.pkl", "rb") as f:
        SHIFT_ANN = pickle.load(f)
    print(f"✓ Loaded {len(SHIFT_ANN)} class-aware augmented annotations")


def _load_ids(path):
    with open(path, "rb") as f:
        return pickle.load(f)


AUG_LIST = "eeg_data/active_indices.pkl"        # originals + aug*
SHIFT_LIST = "eeg_data/active_indices_v4.pkl"   # originals + shift*
CA_LIST = "eeg_data/active_indices_v7.pkl"      # originals + ca*

active_path = {"v4": SHIFT_LIST, "v7": CA_LIST}.get(VARIANT, AUG_LIST)

if VARIANT == "v5":
    # Union of BOTH copy sets over the same originals: take the int ids once,
    # then both families of string ids.
    _a = _load_ids(AUG_LIST)
    _s = _load_ids(SHIFT_LIST)
    _orig = sorted({i for i in _a if isinstance(i, int)} |
                   {i for i in _s if isinstance(i, int)})
    _aug = [i for i in _a if isinstance(i, str)]
    _shift = [i for i in _s if isinstance(i, str)]
    active_ids = _orig + _aug + _shift
    print(f"✓ v5 union: {len(_orig)} originals + {len(_aug)} aug "
          f"+ {len(_shift)} shift = {len(active_ids)}")
elif os.path.exists(active_path):
    active_ids = _load_ids(active_path)
    print(f"\u2713 Using {len(active_ids)} windows actually rendered by Part 2 "
          f"(out of {len(annotations)} total annotations)")
else:
    active_ids = list(range(len(annotations)))
    print("\u26a0\ufe0f  eeg_data/active_indices.pkl not found - assuming ALL windows "
          "were rendered. If you used the augmented Part 2, re-run it first.")

n_original = sum(1 for i in active_ids if isinstance(i, int))
n_augmented = sum(1 for i in active_ids if isinstance(i, str))
print(f"\u2713 Loaded {len(CLASS_MAP)} classes")
print(f"\u2713 {n_original} original windows, {n_augmented} augmented windows "
      f"({len(active_ids)} total to split)")

# =========================
# ID HELPERS
# =========================

_ID_RE = re.compile(r"^([a-z]+)(\d+)_(\d+)$")

def source_index(idx):
    """
    Return the ORIGINAL window index an id refers to.
    - int ids (originals) return themselves.
    - str ids like "aug003214_1" or "shift003214_1" return 3214, the source
      window they were derived from. Parsed by regex rather than a fixed slice
      so the prefix length ("aug" vs "shift") doesn't matter - a hardcoded
      idx[3:9] silently mis-parses "shift003214_1" as 3214 -> "0032".
    """
    if isinstance(idx, int):
        return idx
    m = _ID_RE.match(idx)
    if not m:
        raise ValueError(f"Unrecognised window id: {idx!r}")
    return int(m.group(2))

def get_ann(idx):
    """Annotation for an id.

    Time-shifted copies have their OWN annotation (shifted window_start, event
    list re-filtered to the new span, possibly including events pulled in from
    a neighbouring window). Returning the source annotation for those would
    misreport the class distribution and, worse, silently disagree with the
    label files on disk.
    """
    if isinstance(idx, str) and idx in SHIFT_ANN:
        return SHIFT_ANN[idx]
    return annotations[source_index(idx)]

def fname_stub(idx):
    if isinstance(idx, int):
        return f"{idx:06d}"
    return str(idx)

# =========================
# CREATE DIRECTORY STRUCTURE
# =========================

def create_dataset_structure():
    print(f"\n\U0001F4C1 Creating dataset structure in {DATASET_ROOT}/ ...")

    # Guard: this function deletes DATASET_ROOT wholesale. Refuse to point it
    # at the original dataset, which existing runs are measured against.
    if os.path.abspath(DATASET_ROOT).rstrip("/").endswith("/yolo_dataset"):
        raise SystemExit(
            "Refusing to delete the original yolo_dataset/ - it is the "
            "reference dataset for train_yolov8s-7. Point DATASET_ROOT at a "
            "new folder (e.g. yolo_dataset_v2)."
        )

    if os.path.exists(DATASET_ROOT):
        shutil.rmtree(DATASET_ROOT)
    dirs = [
        f"{DATASET_ROOT}/images/train",
        f"{DATASET_ROOT}/images/val",
        f"{DATASET_ROOT}/images/test",
        f"{DATASET_ROOT}/labels/train",
        f"{DATASET_ROOT}/labels/val",
        f"{DATASET_ROOT}/labels/test",
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("\u2713 Directory structure created")

# =========================
# SUBJECT-BASED (FILE-BASED) STRATIFIED SPLIT
# =========================

# =================# =========================
# WINDOW-LEVEL STRATIFIED SPLIT
# =========================
# Replaces the file-based split. Rationale: events are concentrated in ~113
# files and some classes (Polyspike) live in a single file, so a file-based
# split cannot put every class in every split (Polyspike had Train=0). This
# stratifies by WINDOW instead, so all 5 classes appear in train/val/test.
#
# Leakage control: augmented copies are assigned to the SAME split as the
# exact ORIGINAL window they were derived from, so identical content can never
# straddle the train/test boundary. (Two DIFFERENT windows from the same EDF
# may land in different splits -- mild, accepted, and standard for waveform-
# image detection datasets.)

def _window_dominant_label(idx):
    """Dominant NON-Normal box class in a window, used only to stratify.
    Pure-Normal (background) windows are labelled 'Normal'."""
    ann = get_ann(idx)
    labels = [e["label"] for e in ann["events"]
              if e["label"] != "Normal" and e["label"] in CLASS_MAP]
    if not labels:
        return "Normal"
    return Counter(labels).most_common(1)[0][0]


# =========================
# PATIENT-WISE (FILE-LEVEL) K-FOLD SPLIT  -- used when --fold is given
# =========================
# The window-level split below puts windows from the SAME recording in both
# train and test: measured on yolo_dataset_v6, 857 of 861 test files also
# appear in train, and 30% of test windows have their immediate 10 s neighbour
# in train. That inflates every reported number, and patient-wise splitting is
# the standard expectation in clinical EEG work.
#
# This splits by FILE instead, so no recording ever appears in two splits.
#
# CLASS-AWARE STRATIFICATION: a file's stratum is the RAREST trainable class it
# contains, not the most common one. That matters because the rare classes live
# in very few recordings (Polyspike in 3 files, Sharp Wave in 11). Stratifying
# on the dominant class would let all 3 Polyspike files land in one fold, so
# that class would be absent from test in 4 folds out of 5. Keying on the
# rarest class spreads those files deliberately - with round-robin assignment
# the 3 Polyspike files go to 3 DIFFERENT folds.
#
# sklearn's StratifiedKFold cannot be used here: it refuses any stratum with
# fewer members than n_splits, and Polyspike has 3 files against 5 folds.
# Round-robin within each stratum degrades gracefully instead.

def _file_rarest_class(file_windows, class_counts):
    """Stratum for a file: the globally rarest trainable class it contains,
    or 'Normal' for a file with no trainable events."""
    present = set()
    for idx in file_windows:
        for e in get_ann(idx)["events"]:
            if e["label"] in CLASS_MAP:
                present.add(e["label"])
    if not present:
        return "Normal"
    return min(present, key=lambda c: class_counts[c])


# The recording -> fold assignment is written here the first time it is
# computed and reused by every later build. Without this, the assignment
# silently depends on the augmentation scheme: the stratum is the rarest class
# in a file, rarity is ranked by global box counts, and those counts include the
# augmented copies. The class-aware x6/x8 scheme reorders Sharp Wave against
# Sharp and Slow Wave, which moves files between folds - so a "control" built
# from a different variant would be a DIFFERENT patient split and would not be
# comparable to the run it is meant to control for.
#
# Delete this file only if you intend to re-partition the patients, which
# invalidates comparison against every model already trained.
FOLD_MAP_PATH = "eeg_data/patient_folds.json"


def patient_fold_split(fold):
    print(f"\n\U0001F9EC Performing PATIENT-WISE split, fold {fold} of {N_FOLDS} "
          "(no recording appears in more than one split)...")

    # ---- global class rarity, used to pick each file's stratum ----
    class_counts = Counter()
    for idx in active_ids:
        for e in get_ann(idx)["events"]:
            if e["label"] in CLASS_MAP:
                class_counts[e["label"]] += 1

    # ---- group ORIGINAL windows by source recording ----
    # Augmented ids inherit their source window's file, so grouping the
    # originals is enough; the copies follow in the assignment step below.
    file_of = {}
    windows_by_file = {}
    for idx in active_ids:
        src = source_index(idx)
        if src in file_of:
            continue
        f = annotations[src]["file"]
        file_of[src] = f
        windows_by_file.setdefault(f, []).append(src)

    files = sorted(windows_by_file)
    stratum = {f: _file_rarest_class(windows_by_file[f], class_counts)
               for f in files}

    strat_counts = Counter(stratum.values())
    print(f"\n{len(files)} recordings, stratified by rarest class present:")
    for c, n in sorted(strat_counts.items(), key=lambda x: x[1]):
        print(f"  {c:<25} {n:>5} recordings")

    # ---- round-robin each stratum across the folds ----
    # The rotating offset stops fold 0 from collecting the remainder of every
    # stratum, which would make it systematically larger than the others.
    #
    # Reuse the saved partition when one exists, so every variant and every
    # fold shares ONE patient split and stays mutually comparable.
    if os.path.exists(FOLD_MAP_PATH):
        with open(FOLD_MAP_PATH) as fh:
            fold_of_file = json.load(fh)
        missing = [f for f in files if f not in fold_of_file]
        if missing:
            raise SystemExit(
                f"{FOLD_MAP_PATH} is missing {len(missing)} recording(s) present "
                f"in this variant (e.g. {missing[:3]}). Delete it to re-partition "
                f"- but that invalidates comparison with already-trained models."
            )
        print(f"✓ Reusing saved patient partition from {FOLD_MAP_PATH} "
              f"({len(fold_of_file)} recordings)")
    else:
        rng = np.random.RandomState(RANDOM_SEED)
        fold_of_file = {}
        offset = 0
        for c in sorted(strat_counts):
            fs = sorted(f for f in files if stratum[f] == c)
            rng.shuffle(fs)
            for i, f in enumerate(fs):
                fold_of_file[f] = (offset + i) % N_FOLDS
            offset = (offset + len(fs)) % N_FOLDS
        with open(FOLD_MAP_PATH, "w") as fh:
            json.dump(fold_of_file, fh, indent=1, sort_keys=True)
        print(f"✓ Saved patient partition to {FOLD_MAP_PATH} "
              f"({len(fold_of_file)} recordings) - later builds reuse it")

    # ---- fold k: test = k, val = k+1, train = the rest ----
    test_f = {f for f in files if fold_of_file[f] == fold}
    val_f = {f for f in files if fold_of_file[f] == (fold + 1) % N_FOLDS}
    train_f = set(files) - test_f - val_f

    assert not (train_f & val_f) and not (train_f & test_f) and not (val_f & test_f)

    split_of_file = {}
    for f in train_f:
        split_of_file[f] = "train"
    for f in val_f:
        split_of_file[f] = "val"
    for f in test_f:
        split_of_file[f] = "test"

    # ---- assign every id (originals + copies) to its file's split ----
    train_ids, val_ids, test_ids = [], [], []
    n_aug_held_out = 0
    for idx in active_ids:
        s = split_of_file[annotations[source_index(idx)]["file"]]
        is_aug = isinstance(idx, str)
        if s == "train":
            if is_aug and not INCLUDE_AUGMENTED_IN_TRAIN:
                n_aug_held_out += 1
            else:
                train_ids.append(idx)
        elif is_aug and AUGMENTED_IN_TRAIN_ONLY:
            # Augmented copies are TRAIN-ONLY. Doubly important here: a copy in
            # val/test would be a near-duplicate of a train image AND would
            # reintroduce the leakage this whole split exists to remove.
            n_aug_held_out += 1
        elif s == "val":
            val_ids.append(idx)
        else:
            test_ids.append(idx)

    print(f"\n✓ Recordings: train={len(train_f)}, val={len(val_f)}, "
          f"test={len(test_f)}  (disjoint)")
    print(f"✓ Final ids:  train={len(train_ids)}, val={len(val_ids)}, "
          f"test={len(test_ids)}")
    print(f"✓ Held out {n_aug_held_out} augmented copies from val/test")

    # ---- class coverage check: warn loudly if a class is missing ----
    print("\nPer-class BOX counts in this fold:")
    print(f"  {'class':<25}{'train':>8}{'val':>8}{'test':>8}")
    for c in sorted(CLASS_MAP, key=lambda k: CLASS_MAP[k]):
        row = []
        for ids in (train_ids, val_ids, test_ids):
            row.append(sum(1 for i in ids for e in get_ann(i)["events"]
                           if e["label"] == c))
        flag = "  <-- ABSENT from a split" if min(row) == 0 else ""
        print(f"  {c:<25}{row[0]:>8}{row[1]:>8}{row[2]:>8}{flag}")

    return train_ids, val_ids, test_ids


def stratified_split():
    print("\n\U0001F3B2 Performing WINDOW-level stratified split "
          "(all classes present in every split)...")

    # Unique ORIGINAL window indices (ints) referenced by any active id.
    original_windows = sorted({source_index(idx) for idx in active_ids})

    # Dominant label per original window (for stratification only).
    win_label = {w: _window_dominant_label(w) for w in original_windows}

    label_counts = Counter(win_label.values())
    print("\nWindow-level dominant-class distribution:")
    for cls, cnt in sorted(label_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {cls:<25} {cnt} windows")

    # Group classes with too few windows into 'rare' so sklearn can stratify;
    # their windows still spread proportionally across splits.
    def strat_key(w):
        lbl = win_label[w]
        return lbl if label_counts[lbl] >= 3 else "rare"

    strat = [strat_key(w) for w in original_windows]
    if min(Counter(strat).values()) < 2:
        print("\u26a0\ufe0f  Some stratify class < 2 windows -> non-stratified fallback")
        strat = None

    # First split: train vs (val+test)
    train_w, temp_w = train_test_split(
        original_windows,
        test_size=VAL_RATIO + TEST_RATIO,
        stratify=strat,
        random_state=RANDOM_SEED,
    )

    # Second split: val vs test (re-stratify on the temp subset)
    if strat is not None:
        temp_strat = [strat_key(w) for w in temp_w]
        if min(Counter(temp_strat).values()) < 2:
            temp_strat = None
    else:
        temp_strat = None

    val_w, test_w = train_test_split(
        temp_w,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        stratify=temp_strat,
        random_state=RANDOM_SEED,
    )

    # Map each original window -> its split, then assign EVERY active id
    # (originals + augmented) to the split of its source window.
    split_of = {}
    for w in train_w:
        split_of[w] = "train"
    for w in val_w:
        split_of[w] = "val"
    for w in test_w:
        split_of[w] = "test"

    train_ids, val_ids, test_ids = [], [], []
    n_aug_held_out = 0
    for idx in active_ids:
        s = split_of.get(source_index(idx))
        is_aug = isinstance(idx, str)
        if s == "train":
            if is_aug and not INCLUDE_AUGMENTED_IN_TRAIN:
                n_aug_held_out += 1
            else:
                train_ids.append(idx)
        elif s == "val":
            if is_aug and AUGMENTED_IN_TRAIN_ONLY:
                n_aug_held_out += 1
            else:
                val_ids.append(idx)
        elif s == "test":
            if is_aug and AUGMENTED_IN_TRAIN_ONLY:
                n_aug_held_out += 1
            else:
                test_ids.append(idx)

    print(f"\n\u2713 Original windows: train={len(train_w)}, "
          f"val={len(val_w)}, test={len(test_w)}")
    print(f"\u2713 Final ids: train={len(train_ids)}, "
          f"val={len(val_ids)}, test={len(test_ids)}")
    if AUGMENTED_IN_TRAIN_ONLY:
        where = ("val/test" if INCLUDE_AUGMENTED_IN_TRAIN
                 else "train/val/test - this is the ORIGINALS-ONLY variant")
        print(f"\u2713 Held out {n_aug_held_out} augmented copies from {where}")
        print(f"\u2713 Variant {VARIANT}: train {'includes' if INCLUDE_AUGMENTED_IN_TRAIN else 'EXCLUDES'} "
              f"augmented copies; evaluation is on ORIGINAL windows only")
    else:
        print("\u26a0\ufe0f  AUGMENTED_IN_TRAIN_ONLY=False - val/test contain "
              "near-duplicate augmented copies; reported mAP will be inflated")

    return train_ids, val_ids, test_ids

# COPY FILES TO SPLITS
# =========================

def copy_files_to_splits(train_ids, val_ids, test_ids):
    verb = "Symlinking" if LINK_MODE == "symlink" else "Copying"
    print(f"\n\U0001F4CB {verb} files into {DATASET_ROOT}/ ...")

    splits = {"train": train_ids, "val": val_ids, "test": test_ids}

    missing_images = 0
    for split_name, ids in splits.items():
        pbar = tqdm(ids, desc=f"{verb} {split_name}", leave=False)
        for idx in pbar:
            stub = fname_stub(idx)
            image_file = f"window_{stub}.{IMG_FORMAT}"
            label_file = f"window_{stub}.txt"

            src_image = os.path.join(IMAGE_SOURCE, image_file)
            src_label = os.path.join(LABEL_SOURCE, label_file)

            dst_image = os.path.join(DATASET_ROOT, "images", split_name, image_file)
            dst_label = os.path.join(DATASET_ROOT, "labels", split_name, label_file)

            if os.path.exists(src_image):
                if LINK_MODE == "symlink":
                    # Absolute target, so the link survives regardless of the
                    # cwd Ultralytics happens to resolve paths from.
                    os.symlink(os.path.abspath(src_image), dst_image)
                else:
                    shutil.copy2(src_image, dst_image)
            else:
                missing_images += 1

            # Labels are always real copies - they total ~56 MB and having
            # them independent means a re-render of Part 2 can't silently
            # change the labels an already-trained run was measured against.
            if os.path.exists(src_label):
                shutil.copy2(src_label, dst_label)

    if missing_images:
        print(f"\u26a0\ufe0f  {missing_images} expected image file(s) were missing on disk "
              f"(check IMG_FORMAT matches Part 2's output format)")
    print(f"\u2713 Files {verb.lower()} successfully")

# =========================
# ANALYZE SPLIT DISTRIBUTION
# =========================

def analyze_splits(train_ids, val_ids, test_ids):
    print("\n\U0001F4CA Split Analysis")
    print("-" * 70)

    splits = {"Train": train_ids, "Val": val_ids, "Test": test_ids}

    for split_name, ids in splits.items():
        class_counts = Counter()
        total_events = 0

        for idx in ids:
            ann = get_ann(idx)
            for event in ann["events"]:
                class_counts[event["label"]] += 1
                total_events += 1

        print(f"\n{split_name} Set ({len(ids)} windows):")
        print(f"  Total events: {total_events}")

        if class_counts:
            print(f"  Event distribution:")
            for label, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
                pct = 100 * count / total_events if total_events else 0
                print(f"    - {label:<30s}: {count:>5d} ({pct:>5.1f}%)")

# =========================
# GENERATE data.yaml
# =========================

def generate_data_yaml():
    print("\n\U0001F4DD Generating data.yaml...")

    dataset_root = os.path.abspath(DATASET_ROOT)

    yaml_content = f"""path: {dataset_root}
train: images/train
val: images/val
test: images/test

nc: {len(CLASS_MAP)}
names: ["""

    class_names = sorted(CLASS_MAP.items(), key=lambda x: x[1])
    for name, class_id in class_names:
        yaml_content += f"'{name}', "

    yaml_content = yaml_content.rstrip(", ") + "]\n"

    yaml_path = os.path.join(DATASET_ROOT, "data.yaml")
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"\u2713 Saved to {yaml_path}")
    print("\n\U0001F4C4 data.yaml content:")
    print(yaml_content)

# =========================
# GENERATE STATISTICS
# =========================

def generate_split_statistics(train_ids, val_ids, test_ids):
    report = []
    report.append("\n" + "="*70)
    report.append("DATASET SPLIT STATISTICS")
    report.append("="*70 + "\n")

    # Percentages must be over what actually landed in the dataset, not over
    # every id Part 2 rendered - the v3 variant drops augmented copies from
    # train, so len(active_ids) would understate every split.
    total_windows = len(train_ids) + len(val_ids) + len(test_ids)

    report.append("DATASET OVERVIEW")
    report.append("-" * 70)
    report.append(f"Variant: {VARIANT}  (train "
                  f"{'includes' if INCLUDE_AUGMENTED_IN_TRAIN else 'EXCLUDES'} "
                  f"augmented copies; val/test are originals only)")
    if FOLD is not None:
        report.append(f"Split:   PATIENT-WISE, fold {FOLD} of {N_FOLDS} "
                      f"(no recording appears in more than one split)")
    else:
        report.append("Split:   WINDOW-LEVEL (recordings CAN span splits)")
    report.append(f"Rendered by Part 2 (incl. augmented): {len(active_ids)}")
    report.append(f"Total windows in this dataset:        {total_windows}")
    report.append(f"Train:          {len(train_ids)} ({100*len(train_ids)/total_windows:.1f}%)")
    report.append(f"Validation:     {len(val_ids)} ({100*len(val_ids)/total_windows:.1f}%)")
    report.append(f"Test:           {len(test_ids)} ({100*len(test_ids)/total_windows:.1f}%)")
    report.append("")

    report.append("CLASS DISTRIBUTION")
    report.append("-" * 70)
    report.append(f"{'Class':<30} {'Train':>10} {'Val':>10} {'Test':>10}")
    report.append("-" * 70)

    all_classes = set()
    for idx in active_ids:
        for event in get_ann(idx)["events"]:
            all_classes.add(event["label"])

    def count_for(ids, class_name):
        return sum(1 for idx in ids for event in get_ann(idx)["events"]
                   if event["label"] == class_name)

    for class_name in sorted(all_classes):
        train_count = count_for(train_ids, class_name)
        val_count = count_for(val_ids, class_name)
        test_count = count_for(test_ids, class_name)
        report.append(f"{class_name:<30} {train_count:>10d} {val_count:>10d} {test_count:>10d}")

    report.append("")

    text = "\n".join(report)
    with open(os.path.join(DATASET_ROOT, "split_statistics.txt"), "w") as f:
        f.write(text)

    print(text)
    print(f"\u2713 Statistics saved to {DATASET_ROOT}/split_statistics.txt")

# =========================
# MAIN
# =========================

def main():
    print("\n" + "="*70)
    print("EEG EVENT DETECTION PIPELINE - PART 3")
    print("="*70)

    create_dataset_structure()

    if FOLD is not None:
        train_ids, val_ids, test_ids = patient_fold_split(FOLD)
    else:
        train_ids, val_ids, test_ids = stratified_split()
    if train_ids is None:
        return

    analyze_splits(train_ids, val_ids, test_ids)
    copy_files_to_splits(train_ids, val_ids, test_ids)
    generate_data_yaml()
    generate_split_statistics(train_ids, val_ids, test_ids)

    print("\n" + "="*70)
    print("NEXT STEPS FOR TRAINING")
    print("="*70)
    print("""
1. Install YOLOv8:
   pip install ultralytics

2. Train model:
   python eeg_pipeline_4_train_yolo.py

3. Evaluate and detect:
   python eeg_pipeline_5_inference.py

Dataset location: """ + os.path.abspath(DATASET_ROOT))

    print("\n\u2705 Pipeline Part 3 Complete!\n")


if __name__ == "__main__":
    main()