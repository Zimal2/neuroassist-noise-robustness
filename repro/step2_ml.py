"""Step 2: classic ML (Decision Tree, Random Forest, SVM) on CWT-stat features.

Port of the authors' machinelearning_models.ipynb:
  train = train + valid windows, test = test windows
  StandardScaler -> PCA(0.99 variance) -> classifier
  SVM additionally gets StandardScaler + MinMaxScaler on the PCA features.

DEVIATION: the authors re-read every EDF and filter at 2-45 Hz for these features;
we use the exact windows written as images in step 1 (1-45 Hz, as the paper says).
DEVIATION: the authors' SVM cell scores the model on the *training* set
(print_score(svm_clf, X_train_mm_sc, y_train)); we score on the test set and also
log the training-set score so the two can be compared with the paper.

Usage: python -I repro/step2_ml.py [--svm-max 0] [--models dt,rf,svm] [--wavelets ...]
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

import nmt


def load(wavelet):
    X = {'train': [], 'test': []}; y = {'train': [], 'test': []}
    for f in sorted(glob.glob(str(nmt.WORK / 'features' / '*.npz'))):
        z = np.load(f)
        part = 'test' if str(z['split']) == 'test' else 'train'
        yy = z['y'] if 'y' in z.files else z[f'y_{wavelet}']
        if len(yy):
            X[part].append(z[f'X_{wavelet}']); y[part].append(yy)
    return (np.concatenate(X['train']), np.concatenate(y['train']),
            np.concatenate(X['test']), np.concatenate(y['test']))


def scores(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return dict(pre=round(pr, 3), rec=round(rc, 3), f1=round(f1, 3), acc=round(accuracy_score(y, p), 3),
                cm=confusion_matrix(y, p, labels=[0, 1, 2]).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wavelets', default=','.join(nmt.WAVELETS))
    ap.add_argument('--models', default='dt,rf,svm')
    ap.add_argument('--svm-max', type=int, default=0, help='subsample SVM training set (0 = all)')
    ap.add_argument('--out', default='ml_results.json', help='results file name under WORK/results')
    a = ap.parse_args()
    out = nmt.WORK / 'results'; out.mkdir(parents=True, exist_ok=True)
    res_file = out / a.out
    res = json.loads(res_file.read_text()) if res_file.exists() else {}

    for w in a.wavelets.split(','):
        Xtr, ytr, Xte, yte = load(w)
        print(f'== {w}: train {Xtr.shape} {np.bincount(ytr)}  test {Xte.shape} {np.bincount(yte)}', flush=True)
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        pca = PCA(0.99).fit(Xtr)
        Xtr, Xte = pca.transform(Xtr), pca.transform(Xte)
        print(f'   PCA components for 99% variance: {pca.n_components_}', flush=True)
        res.setdefault(w, {})['pca_components'] = int(pca.n_components_)

        for m in a.models.split(','):
            t = time.time()
            if m == 'dt':
                clf = DecisionTreeClassifier(criterion='entropy', max_features='sqrt', random_state=0,
                                             max_depth=5, min_samples_leaf=1, splitter='best').fit(Xtr, ytr)
                r = scores(yte, clf.predict(Xte))
            elif m == 'rf':
                clf = RandomForestClassifier(n_estimators=100, criterion='entropy', max_features='sqrt',
                                             random_state=0, max_depth=7, min_samples_leaf=2, n_jobs=-1).fit(Xtr, ytr)
                r = scores(yte, clf.predict(Xte))
            elif m == 'svm':
                s2, mm = StandardScaler().fit(Xtr), MinMaxScaler()
                Xs = mm.fit_transform(s2.transform(Xtr)); Xts = mm.transform(s2.transform(Xte))
                idx = np.arange(len(ytr))
                if a.svm_max and len(idx) > a.svm_max:
                    idx = np.random.default_rng(0).choice(idx, a.svm_max, replace=False)
                clf = SVC(kernel='linear', decision_function_shape='ovr', gamma='auto',
                          random_state=0, C=2.0).fit(Xs[idx], ytr[idx])
                r = scores(yte, clf.predict(Xts))
                r['train_set_score_as_in_authors_code'] = scores(ytr[idx], clf.predict(Xs[idx]))
                r['svm_train_n'] = int(len(idx))
            r['seconds'] = round(time.time() - t)
            res[w][m] = r
            print(f'   {m}: pre {r["pre"]} rec {r["rec"]} f1 {r["f1"]} acc {r["acc"]}  ({r["seconds"]}s)', flush=True)
            res_file.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
