"""Shared config + data loading for the NeuroAssist reproduction.

A port of the authors' utils.py / img_extractor.ipynb logic
(github.com/dll-ncai/Localization-of-Abnormalities-in-EEG-Waveforms), adapted to
the local NMT-Events layout and to current pandas/numpy/mne. Deviations from the
authors' code are marked with `DEVIATION:`.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import mne

mne.set_log_level('ERROR')

# ---------------------------------------------------------------- paths / config
DATA = Path('/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_new/NMT_events')
LABELS_CSV = DATA / 'labels_updated.csv'
ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get('NA_WORK', ROOT / 'work'))      # all outputs go here

SFREQ = 200
CHANNELS = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
            'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'PZ', 'CZ']
WAVELETS = ['mexh', 'morl', 'gaus1', 'gaus2']
SCALES = np.arange(1, 24)                       # authors: scales for CWT
CLASS_DIRS = ['Normal', 'Slowing Waves', 'Spike and Sharp waves']   # label 0, 1, 2
SPLITS = ['train', 'valid', 'test']
SEED = 444

# ---------------------------------------------------------------- record list
def load_split(min_age=6):
    """labels_updated.csv -> DataFrame(file, cls, split, age).

    Authors filter `Age >= 6`; a blank age compares False there, so those records
    are dropped too, and we do the same.
    """
    df = pd.read_csv(LABELS_CSV).rename(columns={'file_name': 'file', 'label': 'cls', 'loc': 'split'})
    df['age'] = pd.to_numeric(df['age'], errors='coerce')
    return df[df['age'] >= min_age].reset_index(drop=True)


def edf_path(file, cls):
    return DATA / ('abnormal' if cls == 'abnormal' else 'normal') / file


# ---------------------------------------------------------------- EEG loading
def load_raw(file, cls):
    """Read EDF, drop A1/A2 (data are already referenced), keep the 19 channels.

    DEVIATION: 55 normal records are stored at 100 Hz; the authors' code assumes
    200 Hz everywhere (400-sample windows, *200 in label timing), so we resample
    those to 200 Hz. One record also carries an extra ECG channel, which we drop.
    """
    raw = mne.io.read_raw_edf(edf_path(file, cls), preload=True, exclude=['A1', 'A2'])
    raw.pick(CHANNELS)
    if raw.info['sfreq'] != SFREQ:
        raw.resample(SFREQ)
    return raw


def ica_clean(raw, l_freq=1.0, h_freq=45.0):
    """Authors' 'artifact removal for normal windows': band-pass + picard ICA,
    excluding components whose muscle score > 0.5 * median score."""
    raw = raw.copy()
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_window='hamming')
    raw.set_montage(mne.channels.make_standard_montage('standard_1005'), match_case=False)
    ica = mne.preprocessing.ICA(method='picard', max_iter='auto', random_state=56)
    ica.fit(raw)
    _, scores = ica.find_bads_muscle(raw)
    ica.exclude = np.where(np.array(scores) > np.median(scores) * 0.5)[0].tolist()
    ica.apply(raw)
    return raw


def epochs(raw, overlap):
    return mne.make_fixed_length_epochs(raw, duration=2, overlap=overlap).get_data()


# ---------------------------------------------------------------- labels
# Authors' cleanlabels() dictionary, reduced to the strings present in this copy.
# DEVIATION: 'sharp and delta slow wave' (singular, 37 events) is missing from the
# authors' dictionary (only the plural is there) and would crash their code; it is
# mapped to Slow Waves, as Table 1 of the paper specifies.
_SW = {'delta slow wave', 'delta slow waves', 'delta waves', 'sharp and slow wave',
       'sharp and slow waves', 'sharp and delta slow wave', 'sharp and delta slow waves',
       'slow waves', 'slowing wave'}
_SSW = {'sharp wave', 'sharp waves', 'spike and wave', 'spike wave', 'spikes', 'spike',
        'polyspikes', 'polyspikes and wave', 'polypspikes and wave', 'polyspike and wave'}
_NORMAL = {'no comment', 'nan', 'unknown', 'normal', 'delete previous'}


def label_code(comment):
    c = str(comment).lower().strip()
    if c in _SW:
        return 1
    if c in _SSW:
        return 2
    if c in _NORMAL:
        return 0
    raise KeyError(f'unmapped event label: {comment!r}')


def _t2s(t):
    p = [int(x) for x in str(t).strip().split(':')]
    p += [0] * (4 - len(p))                      # HH:MM:SS[:ms]
    return p[0] * 3600 + p[1] * 60 + p[2] + p[3] / 1000


def read_events(file):
    """Event CSV -> list of (label_code, channel_idx list, start_sample, end_sample).
    Same arithmetic as the authors' extractlabels() (times relative to 'File Start')."""
    num = int(Path(file).stem)
    c = pd.read_csv(DATA / 'csv' / f'{num}.csv')
    off = _t2s(c['File Start'][0])
    ev = []
    for _, r in c.iterrows():
        chans = str(r['Channel names']).split()
        ev.append((label_code(r['Comment']),
                   [i for i, ch in enumerate(CHANNELS) if ch in chans],
                   int((_t2s(r['Start time']) - off) * SFREQ),
                   int((_t2s(r['End time']) - off) * SFREQ)))
    return ev


def window_labels(file, n_samples, n_windows, threshold=25):
    """Per-sample label array -> per (window, channel) label, as the authors'
    sample_labeling() + epoch_windowing(): 2 s windows, 1 s step; a window gets a
    label if more than 25 % of its samples are abnormal, the higher code winning.

    DEVIATION: the authors' sample_labeling() drops events that run past the end
    of the record and can misalign begin/end arrays when doing so; we clip instead.
    """
    lab = np.zeros((len(CHANNELS), n_samples), dtype=np.int8)
    for code, chans, b, e in read_events(file):
        b, e = max(b, 0), min(e, n_samples - 1)
        if e >= b and chans:
            lab[np.ix_(chans, np.arange(b, e + 1))] = code
    win, step = 2 * SFREQ, SFREQ
    thr = round(win * threshold / 100)
    out = np.zeros((n_windows, len(CHANNELS)), dtype=np.int8)
    for j in range(n_windows):
        seg = lab[:, j * step: j * step + win]
        nz = np.count_nonzero(seg, axis=1)
        out[j] = np.where(nz > thr, seg.max(axis=1), 0)
    return out


# ---------------------------------------------------------------- features
def stat_features(x):
    return np.max(x), np.min(x), np.mean(x), np.var(x), np.std(x)


def cwt_features(segment, wavelet):
    """Authors' getCwt(): CWT (fft) over scales 1..23, 5 stats per scale -> 115 values."""
    import pywt
    coef, _ = pywt.cwt(segment, SCALES, wavelet, method='fft')
    return np.array([stat_features(c) for c in coef]).flatten()
