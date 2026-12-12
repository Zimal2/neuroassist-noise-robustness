"""Step 4: the two follow-up reruns, in one pass over the recordings.

A) ML features exactly as the authors' machinelearning_models.ipynb computes them:
   the record is band-passed at 2-45 Hz and cut into 2 s windows with 1 s overlap.
   Abnormal (SW/SSW) windows come from that filtered signal; normal windows come
   from a copy filtered again at 2-45 Hz and ICA-cleaned (their "artifact removal
   for normal windows"). Window/channel choices are the ones step 1 recorded
   (the authors read them from window_tracker.txt). As in their code, the window
   index is looked up in the overlap=1 epochs for every record, normal records
   included (their normal-record images used overlap=0 epochs).
   -> WORK_ML_EXACT/features/<file>.npz

B) The same ML features with symmetric preprocessing: every window, abnormal or
   normal, comes from the 2-45 Hz + ICA-cleaned signal.
   -> WORK_ML_SYM/features/<file>.npz

C) Morlet scalograms with symmetric preprocessing for the CNNs: SW/SSW images of
   abnormal records are redrawn from the 1-45 Hz + ICA-cleaned signal (step 1
   drew them from the unfiltered signal). Normal images are already ICA-cleaned
   in step 1 and are hard-linked, not recomputed.
   -> WORK_CNN_SYM/images/morl/...

Usage: python -I repro/step4_rerun.py [--jobs 6] [--files a.edf,b.edf] [--link-normal]
"""
import argparse, os, sys, time, traceback
import multiprocessing as mp

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pywt

import nmt
import step1_extract as s1

ROOT = nmt.ROOT
WORK_ML_EXACT = ROOT / 'work_ml_exact'
WORK_ML_SYM = ROOT / 'work_ml_sym'
WORK_CNN_SYM = ROOT / 'work_cnn_sym'
DONE = ROOT / 'work_rerun_done'


def filt(raw, lo, hi):
    r = raw.copy()
    r.filter(l_freq=lo, h_freq=hi)            # authors: raw.filter(l_freq=2, h_freq=45), mne defaults
    return r


def ica_only(raw):
    """The authors' ICA block applied to an already-filtered copy: they filter
    rawNormal at 2-45 Hz a second time, then fit picard ICA and drop muscle ICs."""
    import mne
    r = filt(raw, 2, 45)
    r.set_montage(mne.channels.make_standard_montage('standard_1005'), match_case=False)
    ica = mne.preprocessing.ICA(method='picard', max_iter='auto', random_state=56)
    ica.fit(r)
    _, sc = ica.find_bads_muscle(r)
    ica.exclude = np.where(np.array(sc) > np.median(sc) * 0.5)[0].tolist()
    ica.apply(r)
    return r


def save_npz(dst, **kw):
    tmp = dst.with_name(dst.stem + f'.tmp{os.getpid()}.npz')
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, dst)


def run_one(args):
    file, cls, split = args
    ok = DONE / f'{file}.ok'
    if ok.exists():
        return file, 'skip', 0.0
    t = time.time()
    try:
        old = np.load(nmt.WORK / 'features' / f'{file}.npz')
        raw = nmt.load_raw(file, cls)
        raw2 = filt(raw, 2, 45)
        ep2 = nmt.epochs(raw2, overlap=1)
        epN2 = nmt.epochs(ica_only(raw2), overlap=1)
        n = min(len(ep2), len(epN2))
        exact, sym = {}, {}
        if cls == 'abnormal':
            y, win, ch = old['y'], old['win'], old['ch']
            keep = win < n
            y, win, ch = y[keep], win[keep], ch[keep]
            for w in nmt.WAVELETS:
                exact[f'X_{w}'] = np.array([nmt.cwt_features(ep2[j, i] if c else epN2[j, i], w)
                                            for c, j, i in zip(y, win, ch)])
                sym[f'X_{w}'] = np.array([nmt.cwt_features(epN2[j, i], w) for j, i in zip(win, ch)])
            exact['y'] = sym['y'] = y

            # C) symmetric Morlet images for SW/SSW windows
            rawN = nmt.ica_clean(raw, 1, 45)
            fullN = rawN.get_data(); epN = nmt.epochs(rawN, overlap=1)
            file_num = int(file[:-4])
            vmax = {}
            for c, j, i in zip(old['y'], old['win'], old['ch']):
                if c == 0 or j >= len(epN):
                    continue
                if i not in vmax:
                    vmax[i] = s1.cwt_absmax(fullN[i], 'morl')
                p = WORK_CNN_SYM / 'images' / 'morl' / split / nmt.CLASS_DIRS[c] / f'img_{j}_{i}_{file_num}.png'
                if not p.exists():
                    coef, _ = pywt.cwt(epN[j, i], nmt.SCALES, 'morl', method='conv')
                    s1.save_scalogram(coef, vmax[i], p)
        else:
            for w in nmt.WAVELETS:
                win, ch = old[f'win_{w}'], old[f'ch_{w}']
                X = np.array([nmt.cwt_features(epN2[j, i], w) for j, i in zip(win, ch) if j < n])
                exact[f'X_{w}'] = sym[f'X_{w}'] = X
                exact[f'y_{w}'] = sym[f'y_{w}'] = np.zeros(len(X), dtype=int)
        save_npz(WORK_ML_EXACT / 'features' / f'{file}.npz', split=split, cls=cls, **exact)
        save_npz(WORK_ML_SYM / 'features' / f'{file}.npz', split=split, cls=cls, **sym)
        ok.touch()
        return file, 'ok', time.time() - t
    except Exception:
        return file, 'FAIL ' + traceback.format_exc(limit=3), time.time() - t


def link_normal():
    """Hard-link step 1's Morlet Normal images (all ICA-cleaned) into WORK_CNN_SYM."""
    n = 0
    for s in nmt.SPLITS:
        src = nmt.WORK / 'images' / 'morl' / s / 'Normal'
        dst = WORK_CNN_SYM / 'images' / 'morl' / s / 'Normal'
        for p in src.glob('*.png'):
            q = dst / p.name
            if not q.exists():
                os.link(p, q); n += 1
    print(f'linked {n} Normal images', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--files', default='')
    ap.add_argument('--exclude', default='', help='comma-separated records to skip')
    ap.add_argument('--link-normal', action='store_true')
    a = ap.parse_args()
    for d in (WORK_ML_EXACT / 'features', WORK_ML_SYM / 'features', DONE):
        d.mkdir(parents=True, exist_ok=True)
    for s in nmt.SPLITS:
        for c in nmt.CLASS_DIRS:
            (WORK_CNN_SYM / 'images' / 'morl' / s / c).mkdir(parents=True, exist_ok=True)
    if a.link_normal:
        link_normal()
        return

    df = nmt.load_split()
    if a.files:
        df = df[df.file.isin(a.files.split(','))]
    if a.exclude:
        df = df[~df.file.isin(a.exclude.split(','))]
    df = df.sample(frac=1, random_state=0)
    jobs = list(df[['file', 'cls', 'split']].itertuples(index=False, name=None))
    print(f'{len(jobs)} records', flush=True)
    t0, nfail = time.time(), 0
    with mp.get_context('spawn').Pool(a.jobs) as pool:
        for k, (f, st, dt) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            nfail += st.startswith('FAIL')
            print(f'[{k}/{len(jobs)}] {f} {st} {dt:.0f}s  elapsed {(time.time()-t0)/60:.1f} min', flush=True)
    print(f'done, {nfail} failures')


if __name__ == '__main__':
    main()
