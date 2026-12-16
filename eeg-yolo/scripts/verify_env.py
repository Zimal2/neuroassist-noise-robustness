"""
ENVIRONMENT / PATH VERIFICATION  (written 2026-08-21 after the machine move)
===========================================================================
The project was copied from
    /media/tukl/ee279b7d-.../zimal/EEG WORK
to
    /home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK
and the raw corpora moved with it. That broke three things at once: hardcoded
paths in ~20 scripts, all six fold `data.yaml` files, and 1.4 M image symlinks
that still pointed at the old volume. This script checks that all of it is
sound before any GPU time is spent.

Usage:
    python3 verify_env.py            # fast structural checks only (~10 s)
    python3 verify_env.py --eval     # + re-score fold 4 and diff against the
                                     #   recorded 0.4078 (~5-10 min on the 4090)

Exit code is nonzero if any check fails.
"""

import argparse
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
IMG_ROOT = os.path.join(ROOT, "eeg_images_merged4s")
RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"

# fold 4 test split, NMS iou 0.60 - the value recorded in nms_tta_results.json
# and merged4s_cv_results.json before the move. Reproducing it proves the
# weights, the images, the labels and the fold assignment all still line up.
REGRESSION_FOLD = 4
REGRESSION_MAP50 = 0.4078
REGRESSION_TOL = 0.005

_fails = []
_warns = []


def check(name, ok, detail="", warn=False):
    if ok:
        print("  [ OK ] %-42s %s" % (name, detail))
    elif warn:
        _warns.append(name)
        print("  [WARN] %-42s %s" % (name, detail))
    else:
        _fails.append(name)
        print("  [FAIL] %-42s %s" % (name, detail))
    return ok


def section(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


# ---------------------------------------------------------------- packages
def check_packages():
    section("1. PACKAGES")
    try:
        import torch
    except ImportError as e:
        check("torch import", False, str(e))
        return None
    check("torch", True, torch.__version__)
    ok = check("CUDA available", torch.cuda.is_available(),
               torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
    if ok:
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        # PROJECT_NOTES assumes 10 GB, which forced batch <= 4-6 at large imgsz.
        check("VRAM", vram > 20, "%.1f GB" % vram, warn=vram <= 20)

    for mod, attr in [("ultralytics", "__version__"), ("mne", "__version__"),
                      ("cv2", "__version__"), ("numpy", "__version__"),
                      ("pandas", "__version__"), ("matplotlib", "__version__"),
                      ("scipy", "__version__")]:
        try:
            m = __import__(mod)
            check(mod, True, getattr(m, attr, "?"))
        except ImportError as e:
            check(mod, False, str(e))

    # PROJECT_NOTES gotcha #6: OpenCV's Qt plugin aborts at the C level during
    # plotting, past Python's try/except. headless has no Qt plugin to abort.
    try:
        import cv2
        check("opencv is headless build", "headless" in cv2.__file__ or
              not os.path.isdir(os.path.join(os.path.dirname(cv2.__file__), "qt")),
              "no Qt plugin -> cannot hit the plotting abort", warn=True)
    except Exception:
        pass
    return True


# ------------------------------------------------------------------- paths
def check_paths():
    section("2. DATASET + OUTPUT PATHS")
    for label, p in [
        ("NMT_events EDF (abnormal)", "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/abnormal"),
        ("NMT_events EDF (normal)", "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/normal"),
        ("NMT_events CSV", "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events_view/csv"),
        ("NMT-4K root", "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG"),
        ("4 s image corpus", IMG_ROOT),
        ("4 s label corpus", os.path.join(ROOT, "yolo_labels_merged4s")),
        ("training runs dir", RUNS),
    ]:
        n = len(os.listdir(p)) if os.path.isdir(p) else 0
        check(label, os.path.isdir(p), "%s (%d entries)" % (p, n))

    # nothing anywhere may still reference the old host
    stale = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames
                       if not d.startswith(("yolo_dataset_", "eeg_images", "yolo_labels",
                                            "path_repair_backup", "__pycache__", ".git"))]
        for fn in filenames:
            if not fn.endswith((".py", ".sh", ".yaml", ".json")):
                continue
            fp = os.path.join(dirpath, fn)
            if os.path.abspath(fp) == os.path.abspath(__file__):
                continue          # this file quotes the old path in its docstring
            try:
                with open(fp, "r", errors="ignore") as fh:
                    body = fh.read()
                if "media/tukl" in body or "home/tukl" in body:
                    stale.append(os.path.relpath(fp, ROOT))
            except OSError:
                pass
    check("no stale /media/tukl or /home/tukl refs", not stale,
          "clean" if not stale else ", ".join(stale[:5]))


# ---------------------------------------------------------------- manifest
def check_manifest():
    section("3. CORPUS MANIFEST")
    mf = os.path.join(ROOT, "eeg_data/merged_manifest.json")
    if not check("manifest exists", os.path.exists(mf), mf):
        return
    recs = json.load(open(mf))["recordings"]
    check("recordings", len(recs) == 5456, "%d (expect 5456)" % len(recs))

    miss_edf = [r for r in recs if not os.path.exists(r["edf"])]
    check("every EDF resolves", not miss_edf,
          "0 missing" if not miss_edf else "%d MISSING, e.g. %s"
          % (len(miss_edf), miss_edf[0]["edf"]))

    with_csv = [r for r in recs if r.get("csv")]
    miss_csv = [r for r in with_csv if not os.path.exists(r["csv"])]
    check("every annotation CSV resolves", not miss_csv,
          "%d annotated, 0 missing" % len(with_csv) if not miss_csv
          else "%d MISSING" % len(miss_csv))


# ------------------------------------------------------------------- folds
def check_folds():
    section("4. FOLD DATASETS (symlinks + label pairing)")
    import glob
    folds = sorted(glob.glob(os.path.join(ROOT, "yolo_dataset_merged4s*_clean_fold*")))
    check("fold dirs present", len(folds) == 6, "%d found (expect 6)" % len(folds))

    for fold in folds:
        name = os.path.basename(fold)
        yml = os.path.join(fold, "data.yaml")
        if not os.path.exists(yml):
            check(name, False, "no data.yaml")
            continue
        txt = open(yml).read()
        declared = [l.split("path:", 1)[1].strip()
                    for l in txt.splitlines() if l.startswith("path:")]
        path_ok = bool(declared) and os.path.isdir(declared[0])

        bad_link = bad_pair = total = 0
        for split in ("train", "val", "test"):
            idir = os.path.join(fold, "images", split)
            ldir = os.path.join(fold, "labels", split)
            if not os.path.isdir(idir):
                continue
            names = os.listdir(idir)
            total += len(names)
            # sampling: a full 1.4 M-link stat sweep is slow and the relink was
            # verified exhaustively at repair time; 300/split catches regressions
            for n in random.sample(names, min(300, len(names))):
                if not os.path.exists(os.path.join(idir, n)):
                    bad_link += 1
                if not os.path.exists(os.path.join(ldir, os.path.splitext(n)[0] + ".txt")):
                    bad_pair += 1
        check(name, path_ok and not bad_link and not bad_pair,
              "%d imgs | data.yaml path %s | %d dangling | %d unlabelled (sampled)"
              % (total, "ok" if path_ok else "BAD", bad_link, bad_pair))


# ----------------------------------------------------------------- weights
def check_weights():
    section("5. TRAINED WEIGHTS")
    for k in range(5):
        w = os.path.join(RUNS, "train_yolov8s_merged4s_cv%d/weights/best.pt" % k)
        check("merged4s_cv%d best.pt" % k, os.path.exists(w),
              "%.1f MB" % (os.path.getsize(w) / 1e6) if os.path.exists(w) else "MISSING")
    w = os.path.join(RUNS, "train_yolov8s_merged4s5c_cv4/weights/best.pt")
    check("merged4s5c_cv4 best.pt (ablation A2)", os.path.exists(w),
          "%.1f MB" % (os.path.getsize(w) / 1e6) if os.path.exists(w) else "MISSING")


# -------------------------------------------------------------- regression
def check_regression():
    section("6. REGRESSION EVAL - fold %d test split" % REGRESSION_FOLD)
    print("  re-scoring with the pre-move weights; expect mAP50 %.4f +- %.3f"
          % (REGRESSION_MAP50, REGRESSION_TOL))
    print("  (if this matches, weights + images + labels + folds all still align)\n")
    from ultralytics import YOLO
    m = YOLO(os.path.join(RUNS, "train_yolov8s_merged4s_cv%d/weights/best.pt" % REGRESSION_FOLD))
    r = m.val(data=os.path.join(ROOT, "yolo_dataset_merged4s_clean_fold%d/data.yaml" % REGRESSION_FOLD),
              split="test", device=0, iou=0.60, verbose=False, plots=False)
    got = float(r.box.map50)
    d = abs(got - REGRESSION_MAP50)
    print()
    check("mAP50 reproduces", d <= REGRESSION_TOL,
          "got %.4f, recorded %.4f, delta %+.4f" % (got, REGRESSION_MAP50, got - REGRESSION_MAP50))
    print("       mAP50-95 %.4f | P %.3f | R %.3f"
          % (float(r.box.map), float(r.box.mp), float(r.box.mr)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true",
                    help="also re-score fold 4 against its recorded mAP50 (slow)")
    a = ap.parse_args()

    random.seed(0)
    print("EEG -> YOLO environment verification")
    print("project root: %s" % ROOT)

    have_torch = check_packages()
    check_paths()
    check_manifest()
    check_folds()
    check_weights()
    if a.eval:
        if have_torch:
            check_regression()
        else:
            check("regression eval", False, "skipped - torch missing")

    section("RESULT")
    if _fails:
        print("  %d FAILED: %s" % (len(_fails), ", ".join(_fails)))
    if _warns:
        print("  %d warning: %s" % (len(_warns), ", ".join(_warns)))
    if not _fails:
        print("  all checks passed%s" % ("" if a.eval else "  (run with --eval for the GPU regression)"))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
