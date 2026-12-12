"""Figures for RESULTS.md, read from results/*.json. Usage: python -I repro/make_figures.py"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(__file__).resolve().parent.parent / 'results'
OUT = R / 'figures'
W = ['mexh', 'morl', 'gaus1', 'gaus2']
WN = {'mexh': 'Mexican Hat', 'morl': 'Morlet', 'gaus1': 'Gaus1', 'gaus2': 'Gaus2'}
MODELS = [('dt', 'Decision Tree'), ('rf', 'Random Forest'), ('svm', 'SVM'),
          ('effnet', 'EfficientNetB1'), ('googlenet', 'GoogLeNet'), ('vgg16', 'VGG16')]
PAPER = {'dt': [.720, .654, .726, .668], 'rf': [.732, .632, .714, .716], 'svm': [.708, .653, .704, .675],
         'effnet': [.745, .684, .754, .750], 'googlenet': [.778, .737, .780, .767], 'vgg16': [.751, .792, .750, .730]}
TXT, TXT2, GRID, SURF = '#191919', '#666666', '#E6E6E6', '#FFFFFF'
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9c9c9c'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': TXT, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT, 'axes.edgecolor': GRID, 'figure.facecolor': SURF})


def ml(d, w, m):
    if m in ('dt', 'rf'):
        return json.load(open(d / 'ml_results_dt_rf.json'))[w][m]['acc']
    return json.load(open(d / f'ml_results_svm_{w}.json'))[w]['svm']['acc']


def dl(d, w, m):
    return json.load(open(d / f'dl_results_{w}.json'))[w][m]['acc']


def ours(w, m):
    return ml(R, w, m) if m in ('dt', 'rf', 'svm') else dl(R, w, m)


def style(ax):
    ax.grid(axis='x', color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)


# Figure 1: ours vs paper, one panel per wavelet
fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), sharey=True)
ys = list(range(len(MODELS)))[::-1]
for ax, (wi, w) in zip(axes, enumerate(W)):
    for y, (m, _) in zip(ys, MODELS):
        p, o = PAPER[m][wi], ours(w, m)
        ax.plot([p, o], [y, y], color=GRID, lw=2, zorder=1)
        ax.scatter(p, y, s=70, color=GRAY, edgecolor=SURF, lw=2, zorder=2)
        ax.scatter(o, y, s=70, color=BLUE, edgecolor=SURF, lw=2, zorder=3)
    ax.set_title(WN[w], fontsize=12, color=TXT, loc='left')
    ax.set_xlim(0.58, 0.86); ax.set_xticks([0.6, 0.7, 0.8]); style(ax)
axes[0].set_yticks(ys); axes[0].set_yticklabels([n for _, n in MODELS])
fig.supxlabel('Test accuracy', color=TXT2, fontsize=11)
h = [plt.Line2D([], [], marker='o', ls='', color=GRAY, ms=8, label='Paper (Table 3)'),
     plt.Line2D([], [], marker='o', ls='', color=BLUE, ms=8, label='Our reproduction')]
fig.legend(handles=h, loc='upper right', ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
fig.suptitle('Test accuracy: our reproduction vs the paper', x=0.01, ha='left', fontsize=14, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / 'accuracy_vs_paper.png', dpi=150); plt.close(fig)

# Figure 2: effect of even cleaning
rows = [(f'{n}, Morlet', dl(R, 'morl', m), dl(R / 'rerun_cnn_sym', 'morl', m)) for m, n in MODELS[3:]]
rows += [(f'Random Forest, {WN[w]}', ml(R, w, 'rf'), ml(R / 'rerun_ml_sym', w, 'rf')) for w in W]
rows += [(f'SVM, {WN[w]}', ml(R, w, 'svm'), ml(R / 'rerun_ml_sym', w, 'svm')) for w in W]
fig, ax = plt.subplots(figsize=(9, 6.2))
ys = list(range(len(rows)))[::-1]
for y, (lab, a, b) in zip(ys, rows):
    ax.annotate('', xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle='-|>', color='#C8C8C8', lw=1.6, shrinkA=6, shrinkB=6))
    ax.scatter(a, y, s=70, color=GRAY, edgecolor=SURF, lw=2, zorder=3)
    ax.scatter(b, y, s=70, color=ORANGE, edgecolor=SURF, lw=2, zorder=3)
    ax.text(b - 0.008, y, f'{b:.3f}', ha='right', va='center', fontsize=10, color=TXT)
    ax.text(a + 0.008, y, f'{a:.3f}', ha='left', va='center', fontsize=10, color=TXT2)
for sep in (len(rows) - 3.5, len(rows) - 7.5):
    ax.axhline(sep, color=GRID, lw=1)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows]); style(ax)
ax.set_xlim(0.56, 0.87); ax.set_xlabel('Test accuracy')
h = [plt.Line2D([], [], marker='o', ls='', color=GRAY, ms=8, label='Authors’ preprocessing (uneven cleaning)'),
     plt.Line2D([], [], marker='o', ls='', color=ORANGE, ms=8, label='Every window cleaned the same way')]
ax.legend(handles=h, loc='lower center', bbox_to_anchor=(0.4, 1.0), ncol=1, frameon=False)
fig.suptitle('Effect of cleaning all windows the same way', x=0.01, ha='left', fontsize=14, color=TXT)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / 'even_cleaning_effect.png', dpi=150); plt.close(fig)
print('ok')
