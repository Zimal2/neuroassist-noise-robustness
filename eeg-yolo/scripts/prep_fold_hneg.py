"""
HARD-NEGATIVE (+ ARTIFACT) FOLD DATASETS                           (2026-11-29)
==============================================================================
  hneg     = no-neg train (annotated recordings only)
             + hard negatives from mine_hard_negatives.py (NMT-4K normal-read
               recordings, never-read windows where the fold's no-neg model fires
               >= 0.25), empty labels
  hnegart  = hneg + ARTIFACT windows: train-recording grid windows overlapping a
             CSV 'Artifacts' annotation and no kept-class event, empty labels.
             Windows not already rendered are rendered here with the training
             renderer (build_merged_dataset.render_window) into eeg_images_artifact4s/.
val / test = the baseline fold's, unfiltered (identical to every other arm).
Epochs are step-matched to the baseline (12 epochs on the baseline train size)
and written to hneg_epochs.json, which trainYolo.py reads.

Usage: python3 prep_fold_hneg.py --fold 4 [--artifacts]
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
ART_DIR = os.path.join(ROOT, "eeg_images_artifact4s")


def link(src, dst):
    if not os.path.lexists(dst):
        os.symlink(os.path.realpath(src), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--artifacts", action="store_true")
    ap.add_argument("--round2", action="store_true", help="hneg2 = hneg + round-2 hard negatives")
    a = ap.parse_args()
    k = a.fold
    arm = "hnegart" if a.artifacts else ("hneg2" if a.round2 else "hneg")
    base = "yolo_dataset_merged4s_clean_fold%d" % k
    non = "yolo_dataset_merged4s_noneg_clean_fold%d" % k
    dst = "yolo_dataset_merged4s_%s_clean_fold%d" % (arm, k)
    sel = json.load(open("hneg_selected_fold%d.json" % k))
    if a.round2:
        sel["hard"] = sel["hard"] + json.load(open("hneg2_selected_fold%d.json" % k))["hard"]
    di, dl = os.path.join(dst, "images", "train"), os.path.join(dst, "labels", "train")
    os.makedirs(di, exist_ok=True)
    os.makedirs(dl, exist_ok=True)
    n_non = 0
    for n in os.listdir(os.path.join(non, "images", "train")):
        link(os.path.join(non, "images", "train", n), os.path.join(di, n))
        s = os.path.join(non, "labels", "train", n[:-4] + ".txt")
        d = os.path.join(dl, n[:-4] + ".txt")
        if os.path.exists(s) and not os.path.exists(d):
            open(d, "w").write(open(s).read())
        n_non += 1
    for n in sel["hard"]:
        link(os.path.join(base, "images", "train", n), os.path.join(di, n))
        open(os.path.join(dl, n[:-4] + ".txt"), "w").close()
    n_art = 0
    if a.artifacts:
        import build_merged_dataset as B
        import build_neuro_pack as N
        man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
        os.makedirs(ART_DIR, exist_ok=True)
        byrec = {}
        for rid, w in sel["artifacts"]:
            byrec.setdefault(rid, []).append(w)
        for rid, ws in sorted(byrec.items()):
            data = sf = None
            for w in ws:
                ex = os.path.join(base, "images", "train", "%s_w%04d.jpg" % (rid, w))
                if os.path.exists(ex):                       # already a sampled background window
                    name, src = os.path.basename(ex), ex
                else:
                    name = "%s_a%04d.jpg" % (rid, w)
                    src = os.path.join(ART_DIR, name)
                    if not os.path.exists(src):
                        if data is None:
                            data, sf = N.load_signal(man[rid]["edf"])
                        s0 = int(round(w * 4.0 * sf))
                        win = data[:, s0:s0 + int(4.0 * sf)]
                        if win.shape[1] != int(4.0 * sf):
                            continue
                        B.render_window(win, src)
                link(src, os.path.join(di, name))
                lp = os.path.join(dl, name[:-4] + ".txt")
                if not os.path.exists(lp):
                    open(lp, "w").close()
                n_art += 1
    for split in ("val", "test"):
        for sub in ("images", "labels"):
            p = os.path.join(dst, sub, split)
            if not os.path.lexists(p):
                os.symlink(os.path.realpath(os.path.join(base, sub, split)), p)
    yml = open(os.path.join(base, "data.yaml")).read().replace(os.path.abspath(base), os.path.abspath(dst))
    open(os.path.join(dst, "data.yaml"), "w").write(yml)
    n_train = len(os.listdir(di))
    n_base = len(os.listdir(os.path.join(base, "images", "train")))
    ep = max(12, round(12 * n_base / n_train))
    ej = json.load(open("hneg_epochs.json")) if os.path.exists("hneg_epochs.json") else {}
    ej["%s_cv%d" % (arm, k)] = ep
    json.dump(ej, open("hneg_epochs.json", "w"), indent=1)
    print("%s fold %d: train %d = no-neg %d + hard %d + artifact %d  (baseline %d) -> %d epochs"
          % (arm, k, n_train, n_non, len(sel["hard"]), n_art, n_base, ep))


if __name__ == "__main__":
    main()
