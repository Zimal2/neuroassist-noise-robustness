"""
BIPOLAR CORPUS: apply v1's exclusion list and prove the corpus is unchanged
===========================================================================
Writes eeg_data/merged_annotations4s_bipolar_clean.json the same way the v2
clean file was made - by applying v1's own 271-recording clipped list - and
then refuses to continue unless the bipolar corpus matches v1 exactly in
everything except the montage:

  * identical stub set to merged_annotations4s_clean.json
  * every label file identical to v1's in class, x-centre and width
    (only y-centre / height may differ - that is the montage)

Exit code 1 on any mismatch, so the training queue stops instead of training
on a corpus that is not the single-variable comparison it claims to be.
"""
import json
import os
import sys

V1_ANN = "eeg_data/merged_annotations4s_clean.json"
BIP_ANN = "eeg_data/merged_annotations4s_bipolar.json"
BIP_CLEAN = "eeg_data/merged_annotations4s_bipolar_clean.json"
CLIPPED = "eeg_data/clipped_recordings.json"
V1_LAB = "yolo_labels_merged4s"
BIP_LAB = "yolo_labels_merged4s_bipolar"


def key(path):
    out = []
    for line in open(path):
        t = line.split()
        if len(t) == 5:
            out.append((t[0], t[1], t[3]))
    return sorted(out)


def main():
    excl = set(json.load(open(CLIPPED))["recordings"])
    A = json.load(open(BIP_ANN))
    A["windows"] = [w for w in A["windows"] if w["rec_id"] not in excl]
    json.dump(A, open(BIP_CLEAN, "w"))

    v1 = {w["stub"] for w in json.load(open(V1_ANN))["windows"]}
    bip = {w["stub"] for w in A["windows"]}
    print("windows  v1 %d   bipolar %d   only-v1 %d   only-bipolar %d"
          % (len(v1), len(bip), len(v1 - bip), len(bip - v1)))
    bad = 0
    for s in sorted(v1 & bip):
        if key(os.path.join(V1_LAB, s + ".txt")) != key(os.path.join(BIP_LAB, s + ".txt")):
            bad += 1
            if bad <= 5:
                print("  label mismatch:", s)
    print("label files with class/x/width differing from v1: %d" % bad)
    if v1 != bip or bad:
        print("FAIL - bipolar corpus is not a single-variable change vs v1")
        sys.exit(1)
    print("OK - wrote %s; corpus identical to v1 except the montage" % BIP_CLEAN)


if __name__ == "__main__":
    main()
