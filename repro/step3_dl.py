"""Step 3: CNNs (EfficientNetB1, VGG16, GoogLeNet) on scalogram images.

Port of the authors' deeplearning.ipynb + the valid re-split cell of img_extractor:
  - valid images are merged into train, then 15 % of train images per class are
    drawn at random as the validation set (window-level, as the authors did; we
    build file lists instead of moving files)
  - images resized to 224x224 (nearest), scaled by 1/255
  - Adam lr 1e-4, categorical cross-entropy, up to 30 epochs,
    EarlyStopping(val_loss, patience 2), last-epoch weights kept
  - batch 32 train / 16 valid & test; class weights computed but not used (as the authors)
  - EfficientNetB1 from scratch; VGG16 ImageNet weights, last layer -> Dense(3);
    GoogLeNet with two auxiliary heads.
  - The authors score GoogLeNet with predictions[1] (first auxiliary head); we
    report that and the main head.

DEVIATION: tf.data instead of the deprecated ImageDataGenerator (same resize/rescale).

Usage: python -I repro/step3_dl.py --wavelets morl --models vgg16,googlenet,effnet
"""
import argparse, json, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import nmt

import tensorflow as tf
# The GPU is shared with other jobs: cap TF at NA_GPU_MB (default 14 GB) instead of
# letting it grab all 24 GB.
for _g in tf.config.list_physical_devices('GPU'):
    tf.config.set_logical_device_configuration(
        _g, [tf.config.LogicalDeviceConfiguration(memory_limit=int(os.environ.get('NA_GPU_MB', 14000)))])
from tensorflow import keras
from tensorflow.keras import layers as L
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix


def file_lists(wavelet):
    root = nmt.WORK / 'images' / wavelet
    pool = {c: [] for c in range(3)}; test = []
    for c, d in enumerate(nmt.CLASS_DIRS):
        for s in ('train', 'valid'):
            pool[c] += sorted(str(p) for p in (root / s / d).glob('*.png'))
        test += [(str(p), c) for p in sorted((root / 'test' / d).glob('*.png'))]
    rng = random.Random(nmt.SEED); train, valid = [], []
    for c, files in pool.items():
        v = set(rng.sample(files, int(len(files) * 0.15)))
        train += [(f, c) for f in files if f not in v]; valid += [(f, c) for f in files if f in v]
    return train, valid, test


def dataset(items, batch, shuffle, n_out=1):
    paths = [p for p, _ in items]; ys = [c for _, c in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, ys))
    if shuffle:
        ds = ds.shuffle(len(items), seed=nmt.SEED, reshuffle_each_iteration=True)

    def load(p, y):
        img = tf.image.decode_png(tf.io.read_file(p), channels=3)
        img = tf.cast(tf.image.resize(img, (224, 224), method='nearest'), tf.float32) / 255.0
        y = tf.one_hot(y, 3)
        return img, (y if n_out == 1 else tuple([y] * n_out))
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def inception(x, f1, f2a, f2b, f3a, f3b, f4):
    p1 = L.Conv2D(f1, 1, padding='same', activation='relu')(x)
    p2 = L.Conv2D(f2b, 3, padding='same', activation='relu')(L.Conv2D(f2a, 1, padding='same', activation='relu')(x))
    p3 = L.Conv2D(f3b, 5, padding='same', activation='relu')(L.Conv2D(f3a, 1, padding='same', activation='relu')(x))
    p4 = L.Conv2D(f4, 1, padding='same', activation='relu')(L.MaxPooling2D(3, strides=1, padding='same')(x))
    return L.concatenate([p1, p2, p3, p4], axis=-1)


def aux(x):
    x = L.AveragePooling2D(5, strides=3)(x)
    x = L.Flatten()(L.Conv2D(128, 1, padding='same', activation='relu')(x))
    x = L.Dropout(0.7)(L.Dense(1024, activation='relu')(x))
    return L.Dense(3, activation='softmax')(x)


def googlenet():
    """Authors' GoogLeNet(), layer for layer."""
    inp = L.Input((224, 224, 3))
    x = L.Conv2D(64, 7, strides=2, padding='valid', activation='relu')(inp)
    x = L.MaxPooling2D(3, strides=2)(x)
    x = L.Conv2D(64, 1, padding='same', activation='relu')(x)
    x = L.Conv2D(192, 3, padding='same', activation='relu')(x)
    x = L.MaxPooling2D(3, strides=2)(x)
    x = inception(x, 64, 96, 128, 16, 32, 32)
    x = inception(x, 128, 128, 192, 32, 96, 64)
    x = L.MaxPooling2D(3, strides=2)(x)
    x = inception(x, 192, 96, 208, 16, 48, 64)
    x1 = aux(x)
    x = inception(x, 160, 112, 224, 24, 64, 64)
    x = inception(x, 128, 128, 256, 24, 64, 64)
    x = inception(x, 112, 144, 288, 32, 64, 64)
    x2 = aux(x)
    x = inception(x, 256, 160, 320, 32, 128, 128)
    x = L.MaxPooling2D(3, strides=2)(x)
    x = inception(x, 256, 160, 320, 32, 128, 128)
    x = inception(x, 384, 192, 384, 48, 128, 128)
    x = L.Dropout(0.4)(L.GlobalAveragePooling2D()(x))
    out = L.Dense(3, activation='softmax')(x)
    return keras.Model(inp, [out, x1, x2], name='GoogLeNet')


def build(name):
    if name == 'effnet':
        return keras.applications.EfficientNetB1(include_top=True, weights=None, input_shape=(224, 224, 3),
                                                 classes=3, classifier_activation='softmax'), 1
    if name == 'vgg16':
        base = keras.applications.vgg16.VGG16()
        m = keras.Sequential([L.Input((224, 224, 3))] + base.layers[1:-1] + [L.Dense(3, activation='softmax')])
        return m, 1
    if name == 'googlenet':
        return googlenet(), 3
    raise ValueError(name)


def scores(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average='macro', zero_division=0)
    return dict(pre=round(pr, 3), rec=round(rc, 3), f1=round(f1, 3), acc=round(accuracy_score(y, p), 3),
                cm=confusion_matrix(y, p, labels=[0, 1, 2]).tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wavelets', default=','.join(nmt.WAVELETS))
    ap.add_argument('--models', default='effnet,vgg16,googlenet')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--limit', type=int, default=0, help='smoke test: max images per split')
    ap.add_argument('--out', default='dl_results.json')
    a = ap.parse_args()
    out = nmt.WORK / 'results'; out.mkdir(parents=True, exist_ok=True)
    res_file = out / a.out

    for w in a.wavelets.split(','):
        train, valid, test = file_lists(w)
        if a.limit:
            r = random.Random(0)
            train, valid, test = (r.sample(x, min(a.limit, len(x))) for x in (train, valid, test))
        print(f'== {w}: train {len(train)} valid {len(valid)} test {len(test)}', flush=True)
        y_test = np.array([c for _, c in test])
        for name in a.models.split(','):
            keras.backend.clear_session(); tf.keras.utils.set_random_seed(0)
            model, n_out = build(name)
            model.compile(keras.optimizers.Adam(learning_rate=1e-4), loss='categorical_crossentropy',
                          metrics=['accuracy'] * n_out if n_out > 1 else ['accuracy'])
            es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, verbose=1, mode='auto')
            ck = nmt.WORK / 'models' / w; ck.mkdir(parents=True, exist_ok=True)
            t = time.time()
            hist = model.fit(dataset(train, 32, True, n_out), validation_data=dataset(valid, 16, False, n_out),
                             epochs=a.epochs, callbacks=[es], verbose=2)
            model.save(ck / f'{name}.keras')
            pred = model.predict(dataset(test, 16, False, n_out), verbose=0)
            res = json.loads(res_file.read_text()) if res_file.exists() else {}
            r = {'epochs_run': len(hist.history['loss']), 'seconds': round(time.time() - t),
                 'history': {k: [round(float(v), 4) for v in vs] for k, vs in hist.history.items()}}
            if n_out > 1:
                r.update(scores(y_test, pred[1].argmax(1)))          # authors: predictions[1]
                r['main_head'] = scores(y_test, pred[0].argmax(1))
            else:
                r.update(scores(y_test, pred.argmax(1)))
            res.setdefault(w, {})[name] = r
            res_file.write_text(json.dumps(res, indent=1))
            print(f'   {name}: pre {r["pre"]} rec {r["rec"]} f1 {r["f1"]} acc {r["acc"]} '
                  f'({r["epochs_run"]} epochs, {r["seconds"]}s)', flush=True)


if __name__ == '__main__':
    main()
