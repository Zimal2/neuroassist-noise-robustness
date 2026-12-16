"""
EEG EVENT DETECTION PIPELINE - PART 1: LOAD AND CREATE WINDOWS
===============================================================
FINE-GRAINED VERSION with RARE-CLASS PRUNING.

- Reads all EDF files
- Parses CSV annotations with correct "File Start" time anchoring
- Creates 10-second windows with event annotations
- Keeps ALL abnormal (event) windows, subsamples only Normal windows
- Drops rows whose label isn't a canonical class ("No Comment", blanks)
- Counts every class, then DROPS classes with fewer than MIN_BOXES_PER_CLASS
  boxes (e.g. Spike=7), because a handful of boxes can't be learned and only
  pollutes val/test mAP. The final class map is contiguous (no id gaps).
"""

import os
import re
import random
import mne
import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm
from collections import Counter

# =========================
# CONFIGURATION
# =========================

BASE_EEG = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view"
CSV_ROOT = os.path.join(BASE_EEG, "csv")
EDF_ABNORMAL = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/abnormal"
EDF_NORMAL = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/normal"

WINDOW_SEC = 10.0

# Keep EVERY window that contains a real event; subsample only pure-Normal.
NORMAL_KEEP_RATIO = 0.10

# Any fine class with fewer than this many boxes is dropped entirely.
# 50 drops Spike(7); keeps Polyspike(115) and everything larger.
MIN_BOXES_PER_CLASS = 50

random.seed(42)

# =========================
# CANONICAL FINE-GRAINED EVENT CLASSES
# =========================
# Defines what counts as a VALID event label. Anything not here is dropped
# (this filters "No Comment"/blanks). Final ids are assigned dynamically in
# main() from the classes that actually occur AND clear MIN_BOXES_PER_CLASS.
CANONICAL_EVENT_CLASSES = {
    "Sharp Wave",
    "Spike",
    "Spike and Wave",
    "Sharp and Slow Wave",
    "Low Voltage",
    "Delta Slow Wave",
    "Delta and Theta Wave",
    "Theta Wave",
    "Polyspike",
    "Burst Suppression",
    "Triphasic Wave",
    "Artifacts",
    "Slow Wave",
    "High Amplitude Slow",
    "Spindle",
    "K-Complex",
    "Sleep Spindle",
    # Recovered from the dropped-label audit (see LABEL_NORMALIZER below).
    "Generalized Periodic Epileptiform Discharges",
    "Generalized Slowing",
}

LABEL_NORMALIZER = {
    "sharp and slow wave": "Sharp and Slow Wave",
    "sharp and slow": "Sharp and Slow Wave",
    "sharp and delta slow wave": "Sharp and Slow Wave",
    "sharp wave": "Sharp Wave",
    "spike and wave": "Spike and Wave",
    "spike": "Spike",
    "low voltage": "Low Voltage",
    "delta slow wave": "Delta Slow Wave",
    "delta wave": "Delta Slow Wave",
    "delta and theta": "Delta and Theta Wave",
    "theta wave": "Theta Wave",
    "polyspike and wave": "Spike and Wave",
    "polypspike and wave": "Spike and Wave",  # known typo in source CSVs
    "polyspike": "Polyspike",
    "polypspike": "Polyspike",  # known typo in source CSVs
    "burst suppression": "Burst Suppression",
    "triphasic wave": "Triphasic Wave",
    "artifact": "Artifacts",
    "slow wave": "Slow Wave",
    "high amplitude slow": "High Amplitude Slow",
    "spindle": "Spindle",
    "k-complex": "K-Complex",
    "sleep spindle": "Sleep Spindle",

    # ---- recovered labels -------------------------------------------------
    # A full-corpus audit of the 1,189 annotated CSVs found 2,893 rows being
    # dropped across 53 distinct spellings. Only 'Normal' (615), 'No Comment'
    # (136) and 'alpha coma' (73) are genuinely not events; the rest are real
    # annotations lost to wording and typos. These mappings recover ~2,060 of
    # them. Matching is substring-based over keys sorted longest-first, so the
    # band-specific slowing keys win over the generic ones.

    # flat / isoelectric stretches - one clinical pattern, seven spellings
    "no electrical activity": "Low Voltage",
    "no elecctrical activity": "Low Voltage",   # typo in source CSVs
    "no electrical avtivity": "Low Voltage",    # typo in source CSVs
    "no voltage": "Low Voltage",
    "no waveform": "Low Voltage",               # also covers "low volatge (no waveform)"

    # generalized periodic epileptiform discharges (347 rows) - a real
    # epileptiform pattern that was being discarded wholesale
    "generalized periodic epileptiform discharge": (
        "Generalized Periodic Epileptiform Discharges"),

    # slowing, routed by the band the annotator actually named
    "delta to theta slowing": "Delta and Theta Wave",
    "dela to theta slowing": "Delta and Theta Wave",   # typo in source CSVs
    "delta-theta slowing": "Delta and Theta Wave",
    "delta slowing": "Delta Slow Wave",
    "delta low wave": "Delta Slow Wave",
    "theta slowing": "Theta Wave",

    # slowing with no band stated - kept as its own class rather than guessed
    # into Delta, since both fold into "Slowing" at grouping time anyway
    "generalized slowing": "Generalized Slowing",
    "generilized slowing": "Generalized Slowing",      # typo in source CSVs
    "generlized slowing": "Generalized Slowing",       # typo in source CSVs
    "generalizied slowing": "Generalized Slowing",     # typo in source CSVs
    "generaliaed slowing": "Generalized Slowing",      # typo in source CSVs
    "generralized slowing": "Generalized Slowing",     # typo in source CSVs
    "mild slowing": "Generalized Slowing",

    # ---- epileptiform complexes misrouted to slowing (fixed 2026-09-24) ----
    # Substring matching sent these to the generic "delta wave" / "slow wave"
    # keys, i.e. to Slowing. They are spike/sharp-and-slow-wave complexes and
    # belong in Epileptiform. 325 rows in 5 non-clipped recordings.
    "sharp and delta wave": "Sharp and Slow Wave",
    "spike and delta slow wave": "Spike and Wave",
    "sharp ans slow wave": "Sharp and Slow Wave",      # typo in source CSVs
}

_SORTED_NORM_KEYS = sorted(LABEL_NORMALIZER.keys(), key=len, reverse=True)

_UNMATCHED_LABELS_SEEN = set()
_DROPPED_LABELS = Counter()
_CORRUPTED_EDF_FILES = []


def _clean_label_text(text):
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"&", "and", text)
    words = text.split(" ")
    singularized = []
    for w in words:
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        singularized.append(w)
    return " ".join(singularized)


# =========================
# TIME PARSER
# =========================

def time_to_seconds(t):
    if pd.isna(t):
        return None
    try:
        t_str = str(t).strip()
        parts = t_str.split(":")
        if len(parts) == 4:
            h, m, s, ms = parts
            return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000
        elif len(parts) == 3:
            h, m, s = parts
            return int(h) * 3600 + int(m) * 60 + int(s)
        else:
            return None
    except (ValueError, AttributeError):
        return None


# Annotation clocks are wall-clock times with no date attached. A recording
# that starts before midnight and runs past it produces event offsets that are
# negative by almost a full day (e.g. File Start 22:20:09, event 01:01:01 ->
# -21h19m instead of +2h40m). 26 recordings are affected, and because a
# negative offset never overlaps any window their events were silently vanishing
# and the file was being trained as pure background.
#
# Two recordings have SMALL negatives instead (-1.2 s, -29.3 s) - annotator slop
# where the mark sits just before the file start, not a wrap. Those are clamped
# to 0; adding a day to them would be catastrophic. Anything still outside the
# EDF after this is left alone for filter_clipped_recordings.py, which knows the
# duration and is the right place to make that call.
MIDNIGHT_SEC = 86400.0
ANNOTATION_SLOP_SEC = 60.0


def _unwrap_midnight(t):
    if t < -ANNOTATION_SLOP_SEC:
        return t + MIDNIGHT_SEC
    return max(t, 0.0)


def normalize_label(label):
    if pd.isna(label):
        return None
    cleaned = _clean_label_text(label)
    if cleaned in LABEL_NORMALIZER:
        return LABEL_NORMALIZER[cleaned]
    for key in _SORTED_NORM_KEYS:
        if key in cleaned or cleaned in key:
            return LABEL_NORMALIZER[key]
    if label not in _UNMATCHED_LABELS_SEEN:
        _UNMATCHED_LABELS_SEEN.add(label)
        print(f"WARN  Unknown label: {label!r} -> will be DROPPED (not a canonical class)")
    return str(label).strip()


# =========================
# CSV EVENT PARSER (parse ONCE per file)
# =========================

def parse_csv_events(csv_path):
    if csv_path is None:
        return 0.0, []

    df = pd.read_csv(csv_path)
    if len(df) == 0:
        return 0.0, []

    recording_start = None
    if "File Start" in df.columns:
        fs = df["File Start"].dropna()
        if len(fs) > 0:
            recording_start = time_to_seconds(fs.iloc[0])
    if recording_start is None:
        recording_start = time_to_seconds(df.iloc[0].get("Start time"))
    if recording_start is None:
        recording_start = 0.0

    # Some NMT-4K exports carry a second clock pair. On a few files 'Start time'
    # runs exactly an hour ahead (a DST artefact) while 'Processed Start/Stop
    # Time' agrees with the beg/end sample indices in 100% of rows (SS 5.1b).
    # Prefer the Processed pair whenever a row has one.
    use_processed = ("Processed Start Time" in df.columns
                     and "Processed Stop Time" in df.columns)

    events = []
    for _, row in df.iterrows():
        label = row.get("Comment")
        start_t = row.get("Start time")
        end_t = row.get("End time")
        channel = row.get("Channel names")

        if use_processed:
            ps, pe = row.get("Processed Start Time"), row.get("Processed Stop Time")
            if time_to_seconds(ps) is not None and time_to_seconds(pe) is not None:
                start_t, end_t = ps, pe

        if pd.isna(label) or pd.isna(start_t) or pd.isna(end_t):
            continue

        es = time_to_seconds(start_t)
        ee = time_to_seconds(end_t)
        if es is None or ee is None:
            continue

        es -= recording_start
        ee -= recording_start
        es, ee = _unwrap_midnight(es), _unwrap_midnight(ee)
        if ee < es:
            es, ee = ee, es

        norm = normalize_label(label)
        if norm is None:
            continue

        # Drop anything that isn't a known canonical event class.
        if norm not in CANONICAL_EVENT_CLASSES:
            _DROPPED_LABELS[str(label).strip()] += 1
            continue

        events.append({
            "label": norm,
            "event_start": es,
            "event_end": ee,
            "channel": str(channel) if not pd.isna(channel) else "Unknown",
        })

    return recording_start, events


# =========================
# FILE DISCOVERY
# =========================

def find_edf_and_csv_pairs():
    print("Discovering EDF and CSV files...")

    edf_files = []
    csv_files = {}

    for edf_dir in [EDF_ABNORMAL, EDF_NORMAL]:
        if os.path.exists(edf_dir):
            for root, _, files in os.walk(edf_dir):
                for f in files:
                    if f.endswith(".edf"):
                        edf_files.append(os.path.join(root, f))

    if os.path.exists(CSV_ROOT):
        for root, _, files in os.walk(CSV_ROOT):
            for f in files:
                if f.endswith(".csv"):
                    file_id = f.replace(".csv", "")
                    csv_files[file_id] = os.path.join(root, f)

    print(f"Found {len(edf_files)} EDF files")
    print(f"Found {len(csv_files)} CSV files")

    pairs = []
    for edf_path in edf_files:
        edf_name = os.path.basename(edf_path).replace(".edf", "")
        matched_csv = None
        try:
            edf_number = str(int(edf_name))
        except ValueError:
            edf_number = edf_name
        if edf_number in csv_files:
            matched_csv = csv_files[edf_number]
        pairs.append((edf_path, matched_csv))

    matched = sum(1 for _, c in pairs if c is not None)
    normal = sum(1 for _, c in pairs if c is None)

    print(f"Total EDF files: {len(pairs)}")
    print(f"EDFs with CSV (abnormal): {matched}")
    print(f"Normal EDFs (no CSV): {normal}")
    return pairs


# =========================
# PROCESS SINGLE FILE
# =========================

def process_eeg_file(edf_path, csv_path):
    windows = []
    file_metadata = {
        "file": os.path.basename(edf_path),
        "total_windows": 0,
        "windows_with_events": 0,
    }

    try:
        print(f"\nOpening EDF: {os.path.basename(edf_path)}")
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

        data = raw.get_data(units="uV")
        sfreq = raw.info["sfreq"]
        channel_names = raw.ch_names
        total_sec = data.shape[1] / sfreq

        file_metadata["sfreq"] = sfreq
        file_metadata["n_channels"] = len(channel_names)
        file_metadata["duration_sec"] = total_sec

        recording_start, all_events = parse_csv_events(csv_path)

        print(f"Duration: {total_sec:.1f} sec | CSV events: {len(all_events)} "
              f"| Expected windows: {int(total_sec // WINDOW_SEC)}")

        current_start = 0.0
        window_idx = 0
        win_samples = int(WINDOW_SEC * sfreq)

        while current_start + WINDOW_SEC <= total_sec:
            current_end = current_start + WINDOW_SEC
            start_idx = int(current_start * sfreq)
            window_data = data[:, start_idx:start_idx + win_samples]

            if window_data.shape[1] != win_samples:
                current_start += WINDOW_SEC
                continue

            events_in_window = [
                dict(e) for e in all_events
                if e["event_start"] < current_end and e["event_end"] > current_start
            ]

            file_metadata["total_windows"] += 1
            if events_in_window:
                file_metadata["windows_with_events"] += 1
            else:
                events_in_window = [{
                    "label": "Normal",
                    "event_start": current_start,
                    "event_end": current_end,
                    "channel": "All",
                }]

            windows.append({
                "data": window_data,
                "annotation": {
                    "file": file_metadata["file"],
                    "window_idx": window_idx,
                    "window_start": current_start,
                    "window_end": current_end,
                    "sfreq": sfreq,
                    "n_channels": len(channel_names),
                    "channel_names": channel_names,
                    "events": events_in_window,
                },
            })

            current_start += WINDOW_SEC
            window_idx += 1

        return windows, file_metadata

    except Exception as e:
        import traceback
        print("\n" + "=" * 80)
        print(f"ERROR in {os.path.basename(edf_path)}")
        traceback.print_exc()
        print("=" * 80 + "\n")

        _CORRUPTED_EDF_FILES.append({
            "file": os.path.basename(edf_path),
            "path": edf_path,
            "error": str(e),
        })
        return windows, file_metadata


# =========================
# MAIN
# =========================

def main():
    print("\n" + "=" * 70)
    print("EEG EVENT DETECTION PIPELINE - PART 1 (FINE-GRAINED + PRUNED)")
    print("=" * 70 + "\n")

    pairs = find_edf_and_csv_pairs()
    if not pairs:
        print("No EDF-CSV pairs found!")
        return

    all_windows = []
    all_annotations = []
    all_labels = set()
    file_stats = []

    kept_event_windows = 0
    kept_normal_windows = 0

    print(f"\nProcessing {len(pairs)} files...\n")

    for edf_path, csv_path in tqdm(pairs, desc="Files"):
        windows, metadata = process_eeg_file(edf_path, csv_path)

        for w in windows:
            ann = w["annotation"]
            has_event = any(e["label"] != "Normal" for e in ann["events"])

            if has_event or random.random() < NORMAL_KEEP_RATIO:
                all_windows.append(w["data"])
                all_annotations.append(ann)
                if has_event:
                    kept_event_windows += 1
                else:
                    kept_normal_windows += 1

            for event in ann["events"]:
                all_labels.add(event["label"])

        file_stats.append(metadata)

    # ==================
    # COUNT, THEN BUILD PRUNED CLASS MAP
    # ==================
    label_counts = Counter()
    for ann in all_annotations:
        for event in ann["events"]:
            label_counts[event["label"]] += 1

    # keep non-Normal classes that clear the minimum box count
    present_classes = sorted(
        l for l in all_labels
        if l != "Normal" and label_counts[l] >= MIN_BOXES_PER_CLASS
    )
    CLASS_MAP = {name: i for i, name in enumerate(present_classes)}

    dropped_small = sorted(
        (l, label_counts[l]) for l in all_labels
        if l != "Normal" and label_counts[l] < MIN_BOXES_PER_CLASS
    )

    # ==================
    # SUMMARY
    # ==================
    print("\n" + "=" * 70)
    print("PROCESSING COMPLETE")
    print("=" * 70 + "\n")

    print(f"Total windows kept: {len(all_windows)}")
    print(f"  - Event windows kept:  {kept_event_windows}")
    print(f"  - Normal windows kept: {kept_normal_windows} (ratio={NORMAL_KEEP_RATIO})")
    print(f"Total annotations: {len(all_annotations)}")

    print(f"\nFinal trainable classes ({len(CLASS_MAP)}, "
          f"min {MIN_BOXES_PER_CLASS} boxes):")
    for name, cid in CLASS_MAP.items():
        print(f"  {cid:2d} | {name:30s} | {label_counts[name]:6d} boxes")

    if dropped_small:
        print(f"\nDropped rare classes (<{MIN_BOXES_PER_CLASS} boxes):")
        for name, cnt in dropped_small:
            print(f"     {cnt:6d} | {name}")
        print("  -> Part 2 must skip events whose label isn't in the class map "
              "(see the one-line guard).")

    if _DROPPED_LABELS:
        print("\nDropped non-canonical labels (e.g. 'No Comment'):")
        for lbl, cnt in _DROPPED_LABELS.most_common():
            print(f"     {cnt:6d} | {lbl!r}")

    print("\nFull distribution (kept windows):")
    for label, count in sorted(label_counts.items(), key=lambda x: x[1], reverse=True):
        if label == "Normal":
            tag = "bg"
        elif label in CLASS_MAP:
            tag = f"{CLASS_MAP[label]:2d}"
        else:
            tag = "XX"   # dropped rare class
        print(f"  {tag} | {label:30s} | {count:6d} events")

    print("\nFile Statistics:")
    total_files = len(file_stats)
    files_with_events = sum(1 for f in file_stats if f["windows_with_events"] > 0)
    print(f"  Total files processed: {total_files}")
    print(f"  Files with events: {files_with_events}")
    print(f"  Files without events: {total_files - files_with_events}")

    print(f"\nCorrupted/unreadable EDF files: {len(_CORRUPTED_EDF_FILES)}")
    if _CORRUPTED_EDF_FILES:
        for entry in _CORRUPTED_EDF_FILES[:20]:
            print(f"   - {entry['file']}: {entry['error']}")

    if all_windows:
        print(f"\nData shape: {all_windows[0].shape}")

    # ==================
    # SAVE
    # ==================
    print("\nSaving data...")
    os.makedirs("eeg_data", exist_ok=True)

    with open("eeg_data/X_windows.pkl", "wb") as f:
        pickle.dump(all_windows, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open("eeg_data/annotations.pkl", "wb") as f:
        pickle.dump(all_annotations, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open("eeg_data/class_mapping.pkl", "wb") as f:
        pickle.dump(CLASS_MAP, f)
    with open("eeg_data/file_stats.pkl", "wb") as f:
        pickle.dump(file_stats, f)
    with open("eeg_data/corrupted_edf_files.pkl", "wb") as f:
        pickle.dump(_CORRUPTED_EDF_FILES, f)

    with open("eeg_data/classes.txt", "w") as f:
        f.write("EEG Fine-Grained Event Classes (pruned)\n")
        f.write("=" * 50 + "\n\n")
        for name, cid in sorted(CLASS_MAP.items(), key=lambda x: x[1]):
            f.write(f"{cid:2d} | {name} | {label_counts[name]} boxes\n")
        f.write("\n(Normal = background; rare classes below "
                f"{MIN_BOXES_PER_CLASS} boxes dropped)\n")

    with open("eeg_data/corrupted_edf_files.txt", "w") as f:
        f.write(f"Corrupted/unreadable EDF files ({len(_CORRUPTED_EDF_FILES)})\n")
        f.write("=" * 50 + "\n\n")
        for entry in _CORRUPTED_EDF_FILES:
            f.write(f"{entry['file']}\n  path: {entry['path']}\n  error: {entry['error']}\n\n")

    print("Saved: X_windows.pkl, annotations.pkl, class_mapping.pkl, "
          "file_stats.pkl, corrupted_edf_files.pkl, classes.txt")
    print("\nPipeline Part 1 Complete!\n")

    return {
        "windows": all_windows,
        "annotations": all_annotations,
        "class_map": CLASS_MAP,
        "label_counts": label_counts,
    }


if __name__ == "__main__":
    main()