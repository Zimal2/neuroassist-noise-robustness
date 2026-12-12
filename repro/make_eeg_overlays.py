"""EEG traces with annotated events (shaded) and model predictions (outlined).

For a test recording: clean it (1-45 Hz + ICA, as in the even-cleaning rerun), pick the
20 s stretch with the most annotated events, cut 2 s windows with a 1 s step on every
channel, draw each as a Morlet scalogram exactly as in training, and classify it with the
even-cleaning GoogLeNet (auxiliary head, as the authors score it).

Usage: python -I repro/make_eeg_overlays.py 0000893.edf [0000851.edf ...]
"""
import os, sys, tempfile
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pathlib import Path
import numpy as np
import pywt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import tensorflow as tf
from tensorflow import keras

import nmt
import step1_extract as s1

ROOT = nmt.ROOT
MODEL = ROOT / 'work_cnn_sym/models/morl/googlenet.keras'
OUT = ROOT / 'results/figures'
SEG = 20                                  # seconds shown
COL = {1: '#f47230', 2: '#257de0'}         # SW orange, SSW blue
NAME = {1: 'Slow Wave (SW)', 2: 'Spike / Sharp Wave (SSW)'}
TXT, TXT2 = '#191919', '#666666'


def best_start(events, n_sec):
    cover = np.zeros(n_sec + 1)
    for code, chans, b, e in events:
        if code:
            cover[b // nmt.SFREQ: e // nmt.SFREQ + 1] += len(chans)
    sums = np.convolve(cover, np.ones(SEG), mode='valid')
    return int(np.argmax(sums))


def load_img(p):
    img = tf.image.decode_png(tf.io.read_file(p), channels=3)
    return tf.cast(tf.image.resize(img, (224, 224), method='nearest'), tf.float32) / 255.0


def intervals(flags):
    """Per-window flags (1 s step, 2 s long) -> merged (start, end) seconds."""
    out, cur = [], None
    for j, f in enumerate(flags):
        if f and cur is None:
            cur = [j, j + 2]
        elif f:
            cur[1] = j + 2
        elif cur is not None:
            out.append(cur); cur = None
    if cur is not None:
        out.append(cur)
    return out


def run(file, model):
    raw = nmt.load_raw(file, 'abnormal')
    clean = nmt.ica_clean(raw, 1, 45)
    full = clean.get_data()
    events = nmt.read_events(file)
    t0 = best_start(events, full.shape[1] // nmt.SFREQ)
    n_win = SEG - 1
    vmax = [s1.cwt_absmax(full[i], 'morl') for i in range(len(nmt.CHANNELS))]
    with tempfile.TemporaryDirectory(dir='/tmp/claude-1001/s/920876977693/scratchpad') as td:
        paths = []
        for i in range(len(nmt.CHANNELS)):
            for j in range(n_win):
                a = (t0 + j) * nmt.SFREQ
                coef, _ = pywt.cwt(full[i, a:a + 2 * nmt.SFREQ], nmt.SCALES, 'morl', method='conv')
                p = Path(td) / f'{i}_{j}.png'
                s1.save_scalogram(coef, vmax[i], p)
                paths.append(str(p))
        x = tf.stack([load_img(p) for p in paths])
        pred = model.predict(x, batch_size=32, verbose=0)[1].argmax(1).reshape(len(nmt.CHANNELS), n_win)

    # plot
    seg = full[:, t0 * nmt.SFREQ:(t0 + SEG) * nmt.SFREQ]
    seg = seg / np.percentile(np.abs(seg), 99)                     # common scale for all channels
    t = np.arange(seg.shape[1]) / nmt.SFREQ
    gap = 1.0
    fig, ax = plt.subplots(figsize=(15, 9.5))
    nch = len(nmt.CHANNELS)
    a0, a1 = t0 * nmt.SFREQ, (t0 + SEG) * nmt.SFREQ
    for i in range(nch):
        y = (nch - 1 - i) * gap
        for code in (1, 2):                                        # annotation: union per channel and class
            m = np.zeros(a1 - a0, bool)
            for c, chans, b, e in events:
                if c == code and i in chans and e >= a0 and b < a1:
                    m[max(b - a0, 0):min(e - a0, a1 - a0)] = True
            d = np.diff(np.r_[0, m.astype(int), 0]); starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
            for s_, e_ in zip(starts, ends):
                ax.add_patch(Rectangle((s_ / nmt.SFREQ, y - gap / 2), (e_ - s_) / nmt.SFREQ, gap,
                                       facecolor=COL[code], alpha=0.22, lw=0))
        for j in range(n_win):                                     # prediction: bar under the trace, window centre second
            if pred[i, j]:
                ax.add_patch(Rectangle((j + 0.5, y - gap / 2 + 0.04), 1.0, gap * 0.16,
                                       facecolor=COL[int(pred[i, j])], lw=0))
        ax.plot(t, np.clip(seg[i] * 0.35, -0.42, 0.42) + y + 0.06, color='#3A3A3A', lw=0.7)
    ax.set_yticks([(nch - 1 - i) * gap for i in range(nch)]); ax.set_yticklabels(nmt.CHANNELS)
    ax.set_xlim(0, SEG); ax.set_ylim(-gap / 2, nch * gap - gap / 2)
    ax.set_xticks(range(0, SEG + 1, 2)); ax.set_xticklabels([f'{t0 + k}' for k in range(0, SEG + 1, 2)])
    ax.set_xlabel('Time in recording (s)', color=TXT2)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    h = [Rectangle((0, 0), 1, 1, facecolor=COL[c], alpha=0.3, lw=0, label=f'{NAME[c]}: neurologist annotation') for c in (1, 2)]
    h += [Rectangle((0, 0), 1, 1, facecolor=COL[c], lw=0, label=f'{NAME[c]}: model prediction (bar under trace)') for c in (1, 2)]
    ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=10)
    fig.suptitle(f'Recording {file[:-4]} (test set): annotated events vs GoogLeNet predictions',
                 x=0.01, ha='left', fontsize=14, color=TXT)
    fig.text(0.01, 0.005, 'Signal filtered 1–45 Hz and ICA-cleaned. Model: GoogLeNet, Morlet, even-cleaning rerun '
             '(test accuracy 0.721). Each bar is one 2 s window (1 s step), drawn over its centre second; no bar = predicted Normal.', fontsize=9, color=TXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    out = OUT / f'eeg_overlay_{file[:-4]}.png'
    fig.savefig(out, dpi=110); plt.close(fig)

    truth = np.zeros_like(pred)
    lab = nmt.window_labels(file, full.shape[1], full.shape[1] // nmt.SFREQ - 1)
    truth = lab[t0:t0 + n_win].T
    print(f'{file}: t0={t0}s, windows {pred.size}, agreement {np.mean(pred == truth):.2f}, '
          f'truth abnormal {np.mean(truth > 0):.2f}, predicted abnormal {np.mean(pred > 0):.2f} -> {out.name}', flush=True)


if __name__ == '__main__':
    for g in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(g, True)
    model = keras.models.load_model(MODEL, compile=False)
    for f in sys.argv[1:]:
        run(f, model)
