"""
CLASS EXAMPLE IMAGES
====================
Pulls 5 example windows per event class out of the merged corpus and writes them
to class_examples/<id>_<Class Name>/ with the ground-truth box drawn on.

Selection rules (deterministic, no randomness):
  - the window must contain ONLY that class (no mixed-class windows), so the
    picture is unambiguous about what the label refers to
  - the 5 come from 5 DIFFERENT recordings, so a single annotator's habit on one
    recording cannot stand in for the whole class
  - fewest boxes first, then alphabetical by stub

Sources: eeg_data/merged_annotations7.json (which window holds which class),
         yolo_labels_merged7/ (box geometry), eeg_images_merged/ (the render).

Output: class_examples/**/*.jpg  + class_examples/manifest.json
"""

import json
import os
import shutil
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFont

ANN = "eeg_data/merged_annotations7.json"
LABELS = "yolo_labels_merged7"
IMAGES = "eeg_images_merged"
OUT = "class_examples"
N_PER_CLASS = 5

BOX_COLOR = (235, 104, 52)      # orange, sits clear of the 6-colour channel cycle
TEXT_COLOR = (255, 255, 255)
BOX_WIDTH = 3


def load_font(size):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def read_boxes(stub):
    path = os.path.join(LABELS, stub + ".txt")
    boxes = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 5:
                continue
            cid, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            boxes.append((cid, cx, cy, w, h))
    return boxes


def annotate(stub, class_name, dst):
    im = Image.open(os.path.join(IMAGES, stub + ".jpg")).convert("RGB")
    W, H = im.size
    draw = ImageDraw.Draw(im)
    font = load_font(15)

    for _cid, cx, cy, w, h in read_boxes(stub):
        x0, y0 = (cx - w / 2) * W, (cy - h / 2) * H
        x1, y1 = (cx + w / 2) * W, (cy + h / 2) * H
        draw.rectangle([x0, y0, x1, y1], outline=BOX_COLOR, width=BOX_WIDTH)

    # caption bar along the bottom: class name + which window this is
    bar_h = 26
    draw.rectangle([0, H - bar_h, W, H], fill=(11, 11, 11))
    draw.text((8, H - bar_h + 5), f"{class_name}  -  {stub}", fill=TEXT_COLOR, font=font)

    im.save(dst, quality=95)


def main():
    ann = json.load(open(ANN))
    class_map = ann["class_map"]
    inv = {str(v): k for k, v in class_map.items()}

    # pure-class windows, grouped by class then by recording
    by_class = defaultdict(lambda: defaultdict(list))
    for w in ann["windows"]:
        classes = [str(c) for c in w["classes"]]
        if not classes or len(set(classes)) != 1:
            continue
        by_class[classes[0]][w["rec_id"]].append((w["n_boxes"], w["stub"]))

    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    manifest = {}
    for cid in sorted(inv, key=int):
        name = inv[cid]
        # one candidate per recording (its cleanest window), then rank recordings
        per_rec = sorted(
            (sorted(v)[0] + (rec,) for rec, v in by_class[cid].items())
        )
        picked, missing = [], []
        for n_boxes, stub, rec in per_rec:
            if len(picked) == N_PER_CLASS:
                break
            if not os.path.exists(os.path.join(IMAGES, stub + ".jpg")):
                missing.append(stub)
                continue
            if not os.path.exists(os.path.join(LABELS, stub + ".txt")):
                missing.append(stub)
                continue
            picked.append((stub, rec, n_boxes))

        safe = name.replace(" ", "_")
        cdir = os.path.join(OUT, f"{cid}_{safe}")
        os.makedirs(cdir)
        entries = []
        for i, (stub, rec, n_boxes) in enumerate(picked, 1):
            dst = os.path.join(cdir, f"{safe}_{i}_{stub}.jpg")
            annotate(stub, name, dst)
            entries.append({"file": os.path.basename(dst), "stub": stub,
                            "recording": rec, "n_boxes": n_boxes})
        manifest[name] = {
            "class_id": int(cid),
            "folder": os.path.basename(cdir),
            "recordings_available": len(by_class[cid]),
            "examples": entries,
        }
        note = f"  (skipped {len(missing)} with no render)" if missing else ""
        print(f"{name:22s} -> {len(entries)} images from {len(entries)} recordings"
              f"  [{len(by_class[cid])} recordings available]{note}")

    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=2)
    print(f"\nwrote {OUT}/")


if __name__ == "__main__":
    main()
