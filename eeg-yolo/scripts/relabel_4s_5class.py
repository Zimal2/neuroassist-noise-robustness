"""
RELABEL THE 4-SECOND CORPUS WITH THE OLD 5 FINE CLASSES  (ablation A2)
======================================================================
Isolates ONE variable: the class grouping. Everything else - the images, the
window plan, the 4 s length, the clock and label fixes - is held identical,
because this rewrites only the .txt label files against the SAME window list
and the SAME t0 recorded in merged_annotations4s_clean.json. No re-render, so
no 31 GB second copy of the corpus and no risk that a rendering difference
contaminates the comparison.

Geometry comes from build_merged_dataset's own helpers, so a box that appears
in both label sets is byte-identical apart from its class id.

Windows whose only events fall outside the 5 fine classes become background,
exactly as they were in the original 5-class build.

Writes: yolo_labels_merged4s_5c/  and  eeg_data/merged_annotations4s_5c_clean.json

Usage:  python3 relabel_4s_5class.py
"""

import collections
import json
import os

import build_merged_dataset as B
import loadWindows as LW

ANN_IN = "eeg_data/merged_annotations4s_clean.json"
OUT_LABELS = "yolo_labels_merged4s_5c"
OUT_ANN = "eeg_data/merged_annotations4s_5c_clean.json"

CLASS_MAP5 = {"Delta Slow Wave": 0, "Polyspike": 1, "Sharp Wave": 2,
              "Sharp and Slow Wave": 3, "Spike and Wave": 4}


def main():
    A = json.load(open(ANN_IN))
    W = float(A["window_sec"])
    wins = A["windows"]
    print("source     : %s  (%d windows, window_sec=%g)" % (ANN_IN, len(wins), W))

    man = {r["rec_id"]: r for r in json.load(open(B.MANIFEST))["recordings"]}
    os.makedirs(OUT_LABELS, exist_ok=True)

    by_rec = collections.defaultdict(list)
    for w in wins:
        by_rec[w["rec_id"]].append(w)

    boxes = collections.Counter()
    n_ev = n_bg = 0
    out_wins = []

    for i, (rid, ws) in enumerate(sorted(by_rec.items())):
        rec = man[rid]
        evs = []
        if rec.get("csv"):
            try:
                _, parsed = LW.parse_csv_events(rec["csv"])
                evs = [e for e in parsed if e["label"] in CLASS_MAP5]
            except Exception:
                evs = []

        for w in ws:
            w0 = w["t0"]
            w1 = w0 + W
            lines = []
            for e in evs:
                if not (e["event_start"] < w1 and e["event_end"] > w0):
                    continue
                st = max(0.0, e["event_start"] - w0)
                en = min(W, e["event_end"] - w0)
                if en - st < B.MIN_BOX_SEC:
                    continue
                cid = CLASS_MAP5[e["label"]]
                xc = min(max(((st + en) / 2) / W, 0.0), 1.0)
                wd = min(max((en - st) / W, 0.0), 1.0)
                bbox = B.channels_y_bbox(
                    B.resolve_channel_indices(e.get("channel"), B.STD_CHANNELS),
                    len(B.STD_CHANNELS))
                yc, ht = bbox if bbox else (0.5, 1.0)
                lines.append("%d %.6f %.6f %.6f %.6f" % (cid, xc, yc, wd, ht))
                boxes[e["label"]] += 1

            with open(os.path.join(OUT_LABELS, w["stub"] + ".txt"), "w") as fh:
                fh.write("\n".join(lines))
                if lines:
                    fh.write("\n")
            n_ev, n_bg = (n_ev + 1, n_bg) if lines else (n_ev, n_bg + 1)
            out_wins.append({"stub": w["stub"], "rec_id": rid,
                             "window_idx": w["window_idx"], "t0": w0,
                             "event_centred": w.get("event_centred", False),
                             "n_boxes": len(lines),
                             "classes": sorted({l.split()[0] for l in lines})})

        if (i + 1) % 500 == 0:
            print("  %d/%d recordings" % (i + 1, len(by_rec)), flush=True)

    json.dump({"class_map": CLASS_MAP5, "window_sec": W,
               "channels": B.STD_CHANNELS, "windows": out_wins}, open(OUT_ANN, "w"))

    print("\nwindows        : %d  (event %d / background %d)" % (len(out_wins), n_ev, n_bg))
    print("boxes by class :")
    for c in CLASS_MAP5:
        print("   %-24s %8d" % (c, boxes[c]))
    print("   %-24s %8d" % ("TOTAL", sum(boxes.values())))
    print("\nwrote %s and %s" % (OUT_LABELS, OUT_ANN))
    print("NOTE: 3-class build had 142,040 boxes; the drop here is the events "
          "whose fine class is not one of the 5 (Theta, Low Voltage, GPED, ...).")


if __name__ == "__main__":
    main()
