"""
10-SECOND EDF CLIPS FOR THE NEUROLOGIST PACK                       (2026-11-28)
==============================================================================
Turns the page-based pack (build_neuro_pack.py) into one 10 s EDF per page plus
its waveform image, so each window_XXXX.edf has a matching window_XXXX.png.

  * Clips are cut by copying whole 1 s data records from the original EDF: the
    signal bytes are untouched, all channels kept. Header: number of records
    -> 10, start time advanced to the clip start, patient field "X X X X",
    recording field = the window id (no recording names anywhere).
  * The PNG is drawn FROM THE CLIP FILE ITSELF (so it proves the clip reads
    back), time axis 0-10 s, the 4 s to judge shaded.
  * Analyst copy: overlays with original labels / model detections in clip
    time, KEY with the clip offsets, and MODEL_PREDICTIONS_clips.csv.
Reads neuro_pack_analyst/KEY_windows.csv (from build_neuro_pack.py).
"""
import csv
import datetime
import json
import os
import pickle
import shutil

import build_neuro_pack as N

OUT, KEY = "neuro_pack_10s", "neuro_pack_10s_analyst"
PAGE, WIN = 10, 4


def cut_clip(src, dst, start_s, wid):
    with open(src, "rb") as fh:
        h = bytearray(fh.read(256))
        ns = int(h[252:256])
        hs = bytearray(fh.read(ns * 256))
        rec_dur = float(h[244:252])
        assert rec_dur == 1.0, "record duration %s" % rec_dur
        spr = [int(hs[216 * ns + i * 8: 216 * ns + (i + 1) * 8]) for i in range(ns)]
        rsize = 2 * sum(spr)
        fh.seek(256 + ns * 256 + int(start_s) * rsize)
        body = fh.read(PAGE * rsize)
    assert len(body) == PAGE * rsize, "short clip %s @%s" % (src, start_s)
    h[8:88] = b"X X X X".ljust(80)
    h[88:168] = wid.encode().ljust(80)
    try:
        t = datetime.datetime.strptime(h[176:184].decode(), "%H.%M.%S") + datetime.timedelta(seconds=int(start_s))
        h[176:184] = t.strftime("%H.%M.%S").encode()
    except ValueError:
        pass
    h[236:244] = str(PAGE).encode().ljust(8)
    with open(dst, "wb") as fh:
        fh.write(h + hs + body)


def main():
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    kw = list(csv.DictReader(open("neuro_pack_analyst/KEY_windows.csv")))
    P = pickle.load(open(os.path.join(N.SCR, "preds.pkl"), "rb"))
    EV = {}
    for d in (OUT, KEY):
        if os.path.isdir(d):
            shutil.rmtree(d)
    for d in (OUT + "/edf", OUT + "/pages", KEY + "/overlays"):
        os.makedirs(d)
    sheet, key, mp = [], [], []
    for r in kw:
        wid, rid = r["window_id"], r["rec_id"]
        a = float(r["target_start_s"])
        dur = man[rid]["duration_sec"]
        p0 = int(min(max(a - (PAGE - WIN) / 2, 0), dur - PAGE))
        j0 = a - p0
        clip = os.path.join(OUT, "edf", wid + ".edf")
        cut_clip(man[rid]["edf"], clip, p0, wid)
        data, sf = N.load_signal(clip)                    # read the clip back
        assert abs(data.shape[1] / sf - PAGE) < 1e-6
        N.page_png(os.path.join(OUT, "pages", wid + ".png"), data, sf, j0,
                   "%s      %s.edf      judge %.0f - %.0f s" % (wid, wid, j0, j0 + WIN))
        if rid not in EV:
            EV[rid] = N.events_of(man[rid])
        labs = [(e["s"] - p0, e["e"] - p0, [c.split("-")[0].upper() for c in str(e["ch"]).split()], e["group"])
                for e in EV[rid] if e["s"] < p0 + PAGE and e["e"] > p0]
        dets = [x for w in range(p0 // WIN, (p0 + PAGE) // WIN + 1) for x in P[rid].get(w, [])
                if x[2] < p0 + PAGE and x[3] > p0]
        prs = [(x[2] - p0, x[3] - p0, x[4], "%s %.2f" % (N.CLASSES[x[0]], x[1])) for x in dets if x[1] >= 0.15]
        N.page_png(os.path.join(KEY, "overlays", wid + ".png"), data, sf, j0,
                   "%s   [green = original reader, red = model >= 0.15]" % wid, labs, prs)
        for x in sorted(dets, key=lambda x: x[2]):
            if x[1] >= 0.05:
                mp.append({"window_id": wid, "class": N.CLASSES[x[0]], "conf": round(x[1], 3),
                           "start_s_in_clip": round(max(x[2] - p0, 0), 2),
                           "end_s_in_clip": round(min(x[3] - p0, PAGE), 2), "channels": " ".join(x[4])})
        sheet.append({"window_id": wid, "edf_file": wid + ".edf", "judge_start_s": j0, "judge_end_s": j0 + WIN,
                      "event_in_shaded_4s": "", "event_type": "", "onset_s": "", "offset_s": "",
                      "channels": "", "confidence": "", "comments": ""})
        k = dict(r)
        k.update({"clip_file": wid + ".edf", "clip_start_in_recording_s": p0,
                  "judge_start_in_clip_s": j0, "judge_end_in_clip_s": j0 + WIN,
                  "original_labels_in_clip(clip_s)": "; ".join("%s %.2f-%.2f" % (g, s, e) for s, e, _c, g in labs)})
        key.append(k)

    def wcsv(p, rows):
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    wcsv(OUT + "/WINDOW_SHEET.csv", sheet)
    wcsv(KEY + "/KEY_windows.csv", key)
    wcsv(KEY + "/MODEL_PREDICTIONS_clips.csv", mp)
    for f in ("CASES_KEY.csv", "MODEL_PREDICTIONS_full.csv", "ORIGINAL_LABELS_full.csv", "pack_summary.json"):
        shutil.copyfile(os.path.join("neuro_pack_analyst", f), os.path.join(KEY, f))
    print("clips %d, pages %d" % (len(os.listdir(OUT + "/edf")), len(os.listdir(OUT + "/pages"))))


if __name__ == "__main__":
    main()
