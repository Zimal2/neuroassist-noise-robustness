"""Build the 1-class fold-4 dataset. Idempotent - safe to re-run after a kill."""
import os, shutil
SRC="yolo_dataset_merged4s_clean_fold4"; DST="yolo_dataset_merged4s_1c_clean_fold4"
n_img=n_lab=n_box=0
for split in ("train","val","test"):
    os.makedirs(f"{DST}/images/{split}", exist_ok=True)
    os.makedirs(f"{DST}/labels/{split}", exist_ok=True)
    have_i={e.name for e in os.scandir(f"{DST}/images/{split}")}
    for p in os.scandir(f"{SRC}/images/{split}"):
        if p.name not in have_i:
            os.symlink(os.path.realpath(p.path), f"{DST}/images/{split}/{p.name}")
        n_img+=1
    have_l={e.name for e in os.scandir(f"{DST}/labels/{split}")}
    for p in os.scandir(f"{SRC}/labels/{split}"):
        n_lab+=1
        if p.name in have_l: continue
        out=[]
        for ln in open(p.path):
            f=ln.split()
            if len(f)==5: out.append("0 "+" ".join(f[1:])); n_box+=1
        open(f"{DST}/labels/{split}/{p.name}","w").write("\n".join(out)+("\n" if out else ""))
    print("  %-5s images %d labels %d"%(split,n_img,n_lab), flush=True)
open(f"{DST}/data.yaml","w").write(
 f"path: {os.path.abspath(DST)}\ntrain: images/train\nval: images/val\ntest: images/test\n"
 "nc: 1\nnames:\n  0: Event\n")
print("DONE: %d images, %d label files, %d boxes rewritten to class 0"%(n_img,n_lab,n_box))
