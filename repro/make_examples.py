"""Example scalogram images for RESULTS.md. Usage: python -I repro/make_examples.py"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

ROOT = Path(__file__).resolve().parent.parent
W = [('mexh', 'Mexican Hat'), ('morl', 'Morlet'), ('gaus1', 'Gaus1'), ('gaus2', 'Gaus2')]
C = [('Normal', 'Normal'), ('Slowing Waves', 'Slow Wave (SW)'), ('Spike and Sharp waves', 'Spike / Sharp Wave (SSW)')]


def pick(cls):
    """First test image of this class present for all four wavelets."""
    names = None
    for w, _ in W:
        s = {p.name for p in (ROOT / 'work/images' / w / 'test' / cls).glob('*.png')}
        names = s if names is None else names & s
    return sorted(names)[0]


TXT = '#191919'
fig, ax = plt.subplots(4, 3, figsize=(7.5, 10))
for j, (cls, lab) in enumerate(C):
    n = pick(cls)
    for i, (w, wn) in enumerate(W):
        a = ax[i, j]; a.imshow(mpimg.imread(ROOT / 'work/images' / w / 'test' / cls / n)); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if i == 0: a.set_title(lab, fontsize=12, color=TXT)
        if j == 0: a.set_ylabel(wn, fontsize=12, color=TXT)
fig.suptitle('Example scalograms: one 2 s window on one channel\n(rows: wavelet; columns: class; x = time, y = scale: fast at top, slow at bottom)', fontsize=12, color=TXT)
fig.tight_layout(); fig.savefig(ROOT / 'results/figures/scalogram_examples.png', dpi=120); plt.close(fig)

# Same SSW window, Morlet, authors' preprocessing vs even cleaning
cls = 'Spike and Sharp waves'
both = sorted({p.name for p in (ROOT / 'work/images/morl/test' / cls).glob('*.png')} &
              {p.name for p in (ROOT / 'work_cnn_sym/images/morl/test' / cls).glob('*.png')})[0]
fig, ax = plt.subplots(1, 2, figsize=(7, 3.8))
for a, (d, lab) in zip(ax, [('work', 'Authors’ preprocessing (raw signal)'), ('work_cnn_sym', 'Even cleaning (filtered + ICA)')]):
    a.imshow(mpimg.imread(ROOT / d / 'images/morl/test' / cls / both)); a.set_xticks([]); a.set_yticks([]); a.set_title(lab, fontsize=11, color=TXT)
    for s in a.spines.values(): s.set_visible(False)
fig.suptitle('Same spike window (Morlet), two preprocessing choices', fontsize=12, color=TXT)
fig.tight_layout(); fig.savefig(ROOT / 'results/figures/ssw_raw_vs_cleaned.png', dpi=120); plt.close(fig)
print('ok', both)
