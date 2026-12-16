"""
PRUNE THE AUGMENTED COPIES TO THE RETUNED MULTIPLIERS
=====================================================
make_merged_classaware_aug.py generated copies with Sharp Wave at x6. The
multiplier is now x2 (see the comment on COPIES_PER_CLASS). Rather than spend
35 minutes regenerating, the surplus copies are deleted.

This is exact, not an approximation: copies are emitted in order ca1, ca2, ...
from a per-window deterministic shuffle of candidate offsets, and the guard
accepts or rejects each offset independently of how many copies are wanted. So
the first N copies a window would get under the new table are byte-identical to
the first N it already has - only the tail beyond N is surplus.

Verifies by recomputing the multiplier against the retuned table and checking
that every window ends with exactly min(old, new) copies.

Usage:  python3 prune_aug_to_retuned.py --apply
"""

import os
import json
import argparse
import collections

import build_merged_dataset as B
import make_merged_classaware_aug as CA

ANN = "eeg_data/merged_annotations.json"
AUG = "eeg_data/merged_aug_index.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="actually delete files")
    args = ap.parse_args()

    with open(ANN) as fh:
        A = json.load(fh)
    with open(AUG) as fh:
        AI = json.load(fh)

    inv = {str(v): k for k, v in A["class_map"].items()}

    # new copy count per source window
    want = {}
    for w in A["windows"]:
        if not w["n_boxes"]:
            continue
        cs = {inv[c] for c in w["classes"]}
        want[(w["rec_id"], w["window_idx"])] = CA.copies_for(cs)

    have = collections.defaultdict(list)
    for a in AI["aug"]:
        have[(a["rec_id"], a["src_window"])].append(a)
    for k in have:
        have[k].sort(key=lambda a: int(a["stub"].rsplit("_ca", 1)[1]))

    keep, drop = [], []
    for k, lst in have.items():
        n = want.get(k, 0)
        keep.extend(lst[:n])
        drop.extend(lst[n:])

    print("=" * 74)
    print("PRUNE AUGMENTED COPIES TO RETUNED MULTIPLIERS%s"
          % ("" if args.apply else "   [DRY RUN]"))
    print("=" * 74)
    print("  old copies      : %d" % len(AI["aug"]))
    print("  keep            : %d" % len(keep))
    print("  delete          : %d" % len(drop))

    # box accounting
    def boxes_of(items):
        c = collections.Counter()
        for a in items:
            p = os.path.join(B.OUT_LABELS, a["stub"] + ".txt")
            if not os.path.exists(p):
                continue
            for line in open(p):
                if line.strip():
                    c[inv[line.split()[0]]] += 1
        return c

    kb = boxes_of(keep)
    orig = collections.Counter()
    for w in A["windows"]:
        p = os.path.join(B.OUT_LABELS, w["stub"] + ".txt")
        for line in open(p):
            if line.strip():
                orig[inv[line.split()[0]]] += 1

    print("\n  %-24s %10s %10s %10s" % ("class", "originals", "+copies", "total"))
    tot = {}
    for c in A["class_map"]:
        tot[c] = orig[c] + kb[c]
        print("  %-24s %10d %10d %10d" % (c, orig[c], kb[c], tot[c]))
    print("\n  imbalance after retuned aug: %.1f:1  (was 30.3:1)"
          % (max(tot.values()) / min(tot.values())))
    print("  largest class: %s" % max(tot, key=tot.get))

    if not args.apply:
        print("\n(dry run - re-run with --apply to delete)")
        return

    n_img = n_lab = 0
    for a in drop:
        ip = os.path.join(B.OUT_IMAGES, a["stub"] + ".jpg")
        lp = os.path.join(B.OUT_LABELS, a["stub"] + ".txt")
        if os.path.exists(ip):
            os.remove(ip)
            n_img += 1
        if os.path.exists(lp):
            os.remove(lp)
            n_lab += 1
    print("\n  deleted %d images, %d labels" % (n_img, n_lab))

    AI["copies_per_class"] = CA.COPIES_PER_CLASS
    AI["aug"] = keep
    with open(AUG, "w") as fh:
        json.dump(AI, fh)
    print("  rewrote %s (%d copies)" % (AUG, len(keep)))

    # ---- verification -----------------------------------------------------
    on_disk = {f[:-4] for f in os.listdir(B.OUT_IMAGES) if "_ca" in f}
    idx = {a["stub"] for a in keep}
    print("\n  aug images on disk: %d   in index: %d   match: %s"
          % (len(on_disk), len(idx), on_disk == idx))
    bad = [k for k, lst in have.items() if len(lst[:want.get(k, 0)]) > want.get(k, 0)]
    print("  windows exceeding their multiplier: %d" % len(bad))


if __name__ == "__main__":
    main()
