"""
SLOWING SPLIT: focal vs diffuse (4 classes)                          (2026-12-12)
==============================================================================
yolo_dataset_merged4s_slowsplit_clean_fold{k}: the SAME windows as the best single
model's data (yolo_dataset_merged4s_tuev_clean_fold{k}: hneg train + TUEV x3,
baseline val/test). Images are symlinks; labels are rewritten:
  class 1 Slowing box covering <= 10 channels (round(h*21) <= 10) -> 1 "Slowing focal"
  class 1 Slowing box covering  > 10 channels                     -> 3 "Slowing diffuse"
  Epileptiform (0) and Low Voltage (2) unchanged.
Scoring merges 3 back into 1 (infer_slowsplit.py), so results compare 1:1 with
the 3-class arms. New dirs only; nothing existing is modified.
Usage: python3 prep_fold_slowsplit.py --fold 4
"""
import argparse, os

FOCAL_MAX_CH = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    k = ap.parse_args().fold
    src = "yolo_dataset_merged4s_tuev_clean_fold%d" % k
    dst = "yolo_dataset_merged4s_slowsplit_clean_fold%d" % k
    for split in ("train", "val", "test"):
        si, sl = os.path.join(src, "images", split), os.path.join(src, "labels", split)
        di, dl = os.path.join(dst, "images", split), os.path.join(dst, "labels", split)
        os.makedirs(di, exist_ok=True); os.makedirs(dl, exist_ok=True)
        n = {0: 0, 1: 0, 2: 0, 3: 0}
        for name in os.listdir(si):
            d = os.path.join(di, name)
            if not os.path.lexists(d):
                os.symlink(os.path.realpath(os.path.join(si, name)), d)
            lf = os.path.join(sl, name[:-4] + ".txt")
            out = []
            if os.path.exists(lf):
                for line in open(lf):
                    p = line.split()
                    if not p:
                        continue
                    c = int(p[0])
                    if c == 1 and round(float(p[4]) * 21) > FOCAL_MAX_CH:
                        c = 3
                    n[c] += 1
                    out.append(" ".join([str(c)] + p[1:]))
            with open(os.path.join(dl, name[:-4] + ".txt"), "w") as f:
                f.write("\n".join(out) + ("\n" if out else ""))
        print("fold %d %-5s boxes: Epi %d, Slow focal %d, LowV %d, Slow diffuse %d" % (k, split, n[0], n[1], n[2], n[3]))
    with open(os.path.join(dst, "data.yaml"), "w") as f:
        f.write("path: %s\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 4\nnames:\n"
                "  0: Epileptiform\n  1: Slowing focal\n  2: Low Voltage\n  3: Slowing diffuse\n" % os.path.abspath(dst))


if __name__ == "__main__":
    main()
