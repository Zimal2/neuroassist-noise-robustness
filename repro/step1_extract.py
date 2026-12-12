"""Step 1: scalogram images (for the CNNs) + CWT stat features (for classic ML).

Port of the authors' img_extractor.ipynb. One worker per record. For every image it
writes, it also stores the 115 CWT-stat features of the same window, so step 2 does
not have to re-read the EDFs.

Outputs (under WORK):
  images/<wavelet>/<split>/<class>/img_<window>_<channel>_<filenum>.png
  features/<file>.npz          per record: X_<wavelet>, y, win, ch, split
  done/<file>.ok               resume marker

Usage: python -I repro/step1_extract.py [--jobs 20] [--limit N] [--files a.edf,b.edf]
"""
import argparse, os, random, sys, time, traceback
import multiprocessing as mp

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pywt

import nmt

plt.rcParams['figure.dpi'] = 100                 # authors' utils.py
plt.rcParams['figure.figsize'] = [224 / 100, 224 / 100]


def cwt_absmax(x, wavelet):
    """max |CWT(x)| over scales 1..23, one scale at a time (same value as the
    authors' abs(pywt.cwt(full_signal, scales, ...)).max(), far less memory)."""
    return max(np.abs(pywt.cwt(x, [s], wavelet, method='conv')[0]).max() for s in nmt.SCALES)


def save_scalogram(coef, vlim, path):
    """Authors' imshow/savefig call, verbatim."""
    plt.imshow(coef, extent=[1, 31, 31, 1], cmap='nipy_spectral', vmax=vlim, vmin=-vlim)
    plt.axis('off')
    tmp = path.with_name(path.stem + f'.tmp{os.getpid()}.png')   # atomic: a kill never leaves a partial PNG
    plt.savefig(fname=tmp, bbox_inches='tight')
    os.replace(tmp, path)
    plt.clf()
    plt.close()


def out_path(wavelet, split, label, j, i, file_num):
    d = nmt.WORK / 'images' / wavelet / split / nmt.CLASS_DIRS[label]
    return d / f'img_{j}_{i}_{file_num}.png'


def process_abnormal(file, split):
    """Abnormal record: every SW/SSW (window, channel) from the *unfiltered* signal,
    plus every 30th normal window from the filtered + ICA-cleaned signal."""
    file_num = int(file[:-4])
    raw = nmt.load_raw(file, 'abnormal')
    full = raw.get_data()
    ep = nmt.epochs(raw, overlap=1)                       # (n_win, 19, 400)
    lab = nmt.window_labels(file, full.shape[1], ep.shape[0])
    rawN = nmt.ica_clean(raw, 1, 45)
    fullN = rawN.get_data()
    epN = nmt.epochs(rawN, overlap=1)
    n = min(ep.shape[0], epN.shape[0], lab.shape[0])

    rows = []                                             # (label, win, ch, segment-source)
    for i in range(len(nmt.CHANNELS)):
        for j in range(n):
            if lab[j, i] in (1, 2):
                rows.append((int(lab[j, i]), j, i, 'raw'))
            elif j % 30 == 0:
                rows.append((0, j, i, 'ica'))
    feats = {w: [] for w in nmt.WAVELETS}
    for w in nmt.WAVELETS:
        for i in range(len(nmt.CHANNELS)):
            vmax = cwt_absmax(full[i], w)
            vmaxN = cwt_absmax(fullN[i], w)
            for k, (label, j, ch, src) in enumerate(rows):
                if ch != i:
                    continue
                seg = ep[j, i] if src == 'raw' else epN[j, i]
                coef, _ = pywt.cwt(seg, nmt.SCALES, w, method='conv')
                p = out_path(w, split, label, j, i, file_num)
                if not p.exists():
                    save_scalogram(coef, vmax if src == 'raw' else vmaxN, p)
                feats[w].append((k, nmt.cwt_features(seg, w)))
    return rows, feats


def process_normal(file, split, window_num=195):
    """Normal record: filtered + ICA, non-overlapping windows, 10 random windows per
    channel for channels 0..17 (the authors' pool had 18 workers, so CZ is never used).

    The authors' workers all inherit the same RNG state (seeded 444 before the loop),
    so each (file, channel) draws from a fresh Random(444); we reproduce that.
    """
    file_num = int(file[:-4])
    raw = nmt.ica_clean(nmt.load_raw(file, 'normal'), 1, 45)
    full = raw.get_data()
    ep = nmt.epochs(raw, overlap=0)
    win_ch = int(window_num / 19)
    picks = {}
    for i in range(18):
        rng = random.Random(nmt.SEED)
        picks[i] = {w: [rng.randint(0, ep.shape[0] - 1) for _ in range(win_ch)] for w in nmt.WAVELETS}
    rows, feats = [], {w: [] for w in nmt.WAVELETS}
    # one row per unique (window, channel) image; images with the same name overwrite
    for w in nmt.WAVELETS:
        for i in range(18):
            vmax = cwt_absmax(full[i], w)
            for j in dict.fromkeys(picks[i][w]):
                coef, _ = pywt.cwt(ep[j, i], nmt.SCALES, w, method='conv')
                p = out_path(w, split, 0, j, i, file_num)
                if not p.exists():
                    save_scalogram(coef, vmax, p)
                rows.append((w, 0, j, i))
                feats[w].append(nmt.cwt_features(ep[j, i], w))
    return rows, feats


def run_one(args):
    file, cls, split = args
    ok = nmt.WORK / 'done' / f'{file}.ok'
    if ok.exists():
        return file, 'skip', 0.0
    t = time.time()
    try:
        out = {}
        if cls == 'abnormal':
            rows, feats = process_abnormal(file, split)
            for w in nmt.WAVELETS:
                out[f'X_{w}'] = np.array([f for _, f in sorted(feats[w], key=lambda x: x[0])])
            out['y'] = np.array([r[0] for r in rows]); out['win'] = np.array([r[1] for r in rows])
            out['ch'] = np.array([r[2] for r in rows])
        else:
            rows, feats = process_normal(file, split)
            for w in nmt.WAVELETS:
                rw = [r for r in rows if r[0] == w]
                out[f'X_{w}'] = np.array(feats[w])
                out[f'win_{w}'] = np.array([r[2] for r in rw]); out[f'ch_{w}'] = np.array([r[3] for r in rw])
                out[f'y_{w}'] = np.zeros(len(rw), dtype=int)
        dst = nmt.WORK / 'features' / f'{file}.npz'
        tmp = dst.with_name(f'{file}.tmp{os.getpid()}.npz')
        np.savez_compressed(tmp, split=split, cls=cls, **out)
        os.replace(tmp, dst)                         # atomic
        ok.touch()
        return file, 'ok', time.time() - t
    except Exception:
        return file, 'FAIL ' + traceback.format_exc(limit=3), time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--files', default='')
    ap.add_argument('--reverse', action='store_true', help='walk the job list from the end (for a 2nd instance)')
    a = ap.parse_args()

    for w in nmt.WAVELETS:
        for s in nmt.SPLITS:
            for c in nmt.CLASS_DIRS:
                (nmt.WORK / 'images' / w / s / c).mkdir(parents=True, exist_ok=True)
    (nmt.WORK / 'features').mkdir(parents=True, exist_ok=True)
    (nmt.WORK / 'done').mkdir(parents=True, exist_ok=True)

    df = nmt.load_split()
    if a.files:
        df = df[df.file.isin(a.files.split(','))]
    # shuffled order: large recordings spread out instead of loading together
    # (8 large records at once tripped systemd-oomd)
    df = df.sample(frac=1, random_state=0)
    jobs = list(df[['file', 'cls', 'split']].itertuples(index=False, name=None))
    if a.reverse:
        jobs = jobs[::-1]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f'{len(jobs)} records -> {nmt.WORK}', flush=True)
    t0, nfail = time.time(), 0
    # 'spawn': forked workers from a threaded parent deadlocked on inherited locks
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for k, (f, st, dt) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            nfail += st.startswith('FAIL')
            print(f'[{k}/{len(jobs)}] {f} {st} {dt:.0f}s  elapsed {(time.time()-t0)/60:.1f} min', flush=True)
    print(f'done, {nfail} failures')


if __name__ == '__main__':
    main()
