"""
TUEV EXTERNAL TEST, 60 Hz NOTCH variant                             (2026-12-09)
Identical to build_tuev.py (imported, not modified) except every EDF is notch
filtered at 60 and 120 Hz (US mains) right after loading, before resampling.
Writes tuev_ext_notch/ only.
"""
import os
import mne
import build_tuev as T

T.OUT = "tuev_ext_notch"
T.IMG = os.path.join(T.OUT, "yolo_dataset", "images", "test")
T.LBL = os.path.join(T.OUT, "yolo_dataset", "labels", "test")
_read = mne.io.read_raw_edf


def _read_notch(*a, **k):
    raw = _read(*a, **k)
    raw.notch_filter([60.0, 120.0], picks="all", verbose=False)
    return raw


T.mne.io.read_raw_edf = _read_notch

if __name__ == "__main__":
    T.main()
