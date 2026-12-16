"""
TUEV EXTERNAL TEST SET - render                                     (2026-12-09)
==============================================================================
Renders TUH EEG Events v2.0.1 (518 EDFs, train+eval, 250 Hz, 149 h) with the
EXACT baseline render of build_merged_dataset.py (21 referential channels in the
same order, resampled to 200 Hz, 4 s windows, per-channel z-scoring, 640x640).
Nothing existing is touched: everything goes under tuev_ext/.

TUEV labels (.rec): channel (0-21, TCP bipolar pair), start s, stop s, code
  1 spsw, 2 gped, 3 pled, 4 eyem, 5 artf, 6 bckg   (rows are ~1 s per channel)
Events: rows of the same code that overlap/touch in time (any channel) are merged
into ONE event; its electrodes = union of the pairs' electrodes -> box rows, as
our NMT events (time range + channel list -> one min..max box).
  SPSW + GPED -> Epileptiform (class 0) written to the YOLO label file.
  PLED        -> kept OUT of the label file (scored separately, not in the main
                 metrics: windows holding PLED are excluded there).
  EYEM, ARTF  -> negatives; every window that holds one is kept.
  BCKG-only   -> negatives; ALL kept (only 2.4 h of the 149 h is labelled at all,
                 so the NMT 10% background sample would leave almost nothing).
Windows not covered by any label row are skipped (unannotated time may hold events).
Grid 4 s windows + one event-centred window per boundary-straddling event (same
rule as the NMT build).

Writes tuev_ext/yolo_dataset/{images,labels}/test, tuev_ext/windows.json.
"""
import glob
import json
import multiprocessing as mp
import os
import sys
import time

import mne
import numpy as np

import build_merged_dataset as B

SRC = "/home/ahmadsarmadali/TUEV/TUEV/v2.0.1/edf"
OUT = "tuev_ext"
IMG = os.path.join(OUT, "yolo_dataset", "images", "test")
LBL = os.path.join(OUT, "yolo_dataset", "labels", "test")
TCP = [("FP1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"), ("FP2", "F8"), ("F8", "T4"),
       ("T4", "T6"), ("T6", "O2"), ("A1", "T3"), ("T3", "C3"), ("C3", "CZ"), ("CZ", "C4"),
       ("C4", "T4"), ("T4", "A2"), ("FP1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
       ("FP2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2")]
CODE = {1: "spsw", 2: "gped", 3: "pled", 4: "eyem", 5: "artf", 6: "bckg"}
WIN = B.WINDOW_SEC
mne.set_log_level("ERROR")


def read_rec(path):
    rows = []
    for line in open(path):
        t = line.strip().split(",")
        if len(t) == 4:
            rows.append((int(t[0]), float(t[1]), float(t[2]), int(t[3])))
    return rows


def merge_events(rows):
    """same-code rows overlapping/touching in time -> events {code, start, end, electrodes}."""
    ev = []
    for code in (1, 2, 3, 4, 5):
        rs = sorted((s, e, ch) for ch, s, e, c in rows if c == code)
        cur = None
        for s, e, ch in rs:
            if cur and s <= cur["end"]:
                cur["end"] = max(cur["end"], e)
                cur["el"].update(TCP[ch])
            else:
                cur = {"code": CODE[code], "start": s, "end": e, "el": set(TCP[ch])}
                ev.append(cur)
    for e in ev:
        e["el"] = sorted(e["el"])
    return ev


def process(edf):
    split = edf.split(os.sep)[-3]
    name = os.path.basename(edf)[:-4]
    rid = "tuev_%s_%s" % (split, name)
    out = {"rec_id": rid, "split": split, "edf": edf, "windows": [], "events": [], "error": None}
    try:
        rows = read_rec(edf[:-4] + ".rec")
        events = merge_events(rows)
        out["events"] = [dict(e) for e in events]
        raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
        key = {n.upper().replace("EEG ", "").split("-")[0].strip(): n for n in raw.ch_names}
        raw.pick([key[c] for c in B.STD_CHANNELS])
        if float(raw.info["sfreq"]) != B.TARGET_SFREQ:
            raw.resample(B.TARGET_SFREQ)
        data = raw.get_data(units="uV")
        sf = float(raw.info["sfreq"])
        total = data.shape[1] / sf
        ns = int(WIN * sf)
        cover = [(s, e) for _ch, s, e, _c in rows]          # any label row = annotated time
        plan = [(w * WIN, "w%04d" % w, w) for w in range(int(total // WIN))]
        seen = {int(round(w0 * sf)) for w0, _t, _w in plan}
        for k, e in enumerate(events):
            if e["code"] not in ("spsw", "gped", "pled") or e["end"] - e["start"] >= WIN:
                continue
            if int(e["start"] // WIN) == int(e["end"] // WIN) or total <= WIN:
                continue
            mid = (e["start"] + e["end"]) / 2
            s0 = int(round(min(max(mid - WIN / 2, 0.0), total - WIN) * sf))
            if s0 not in seen:
                seen.add(s0)
                plan.append((s0 / sf, "e%04d" % k, -1))
        for w0, tag, widx in plan:
            w1 = w0 + WIN
            if not any(s < w1 and e > w0 for s, e in cover):
                continue
            inw = [e for e in events if e["start"] < w1 and e["end"] > w0]
            codes = sorted({e["code"] for e in inw})
            epi = [e for e in inw if e["code"] in ("spsw", "gped")]
            s0 = int(round(w0 * sf))
            win = data[:, s0:s0 + ns]
            if win.shape[1] != ns:
                continue
            stub = "%s_%s" % (rid, tag)
            lines = []
            for e in epi:
                st, en = max(0.0, e["start"] - w0), min(WIN, e["end"] - w0)
                if en - st < B.MIN_BOX_SEC:
                    continue
                idx = sorted(B.STD_CHANNELS.index(c) for c in e["el"])
                yc, ht = B.channels_y_bbox(idx, len(B.STD_CHANNELS))
                lines.append("0 %.6f %.6f %.6f %.6f" % ((st + en) / 2 / WIN, yc, (en - st) / WIN, ht))
            pled = [[max(0.0, e["start"] - w0) / WIN, min(WIN, e["end"] - w0) / WIN]
                    for e in inw if e["code"] == "pled"]
            B.render_window(win, os.path.join(IMG, stub + ".jpg"))
            with open(os.path.join(LBL, stub + ".txt"), "w") as fh:
                fh.write("".join(l + "\n" for l in lines))
            out["windows"].append({"stub": stub, "t0": round(w0, 3), "widx": widx, "codes": codes,
                                   "n_epi": len(lines), "pled": pled})
        del data, raw
    except Exception as ex:
        out["error"] = repr(ex)
    return out


def main():
    os.makedirs(IMG, exist_ok=True)
    os.makedirs(LBL, exist_ok=True)
    edfs = sorted(glob.glob(os.path.join(SRC, "*", "*", "*.edf")))
    if "--dry-run" in sys.argv:
        edfs = edfs[:3]
    nw = int(os.environ.get("TUEV_WORKERS", "6"))
    t = time.time()
    res = []
    with mp.Pool(nw, maxtasksperchild=20) as pool:
        for i, r in enumerate(pool.imap_unordered(process, edfs)):
            res.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(edfs):
                print("%d/%d recs  %d windows  %.0fs" % (i + 1, len(edfs), sum(len(x["windows"]) for x in res),
                                                      time.time() - t), flush=True)
    bad = [r for r in res if r["error"]]
    for r in bad:
        print("ERROR", r["rec_id"], r["error"])
    json.dump(sorted(res, key=lambda r: r["rec_id"]), open(os.path.join(OUT, "windows.json"), "w"))
    W = [w for r in res for w in r["windows"]]
    print("recs %d (errors %d)  windows %d  epi-windows %d  epi-boxes %d  pled-windows %d  artf/eyem-windows %d"
          % (len(res), len(bad), len(W), sum(w["n_epi"] > 0 for w in W), sum(w["n_epi"] for w in W),
             sum(bool(w["pled"]) for w in W), sum(any(c in ("artf", "eyem") for c in w["codes"]) for w in W)))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
