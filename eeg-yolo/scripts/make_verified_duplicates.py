"""
REGENERATE eeg_data/verified_duplicates.json
============================================
Written 2026-11-25 when the project moved to a new host without eeg_data/.
The original generator was not in the repo; this reproduces the rule recorded
in build_merged_manifest.py's docstring:

    old <N>.edf  ==  NMT-4K mh_2020_<N:07d>.edf   iff
      (a) equal EDF (n_records, record_duration) in the header, and
      (b) median per-channel Pearson correlation on the decoded signal, over the
          channels both files share, at zero lag, is high.

The original run reported 122 id-rule candidates, 116 verified, real twins at
r = 0.957-1.000 and 6 coincidental id collisions. The script prints the full
correlation distribution so the gap between twins and collisions can be seen,
rather than trusting a threshold blindly.

Output format (what build_merged_manifest / multireader_eval read):
    {"abnormal": {"dup": [[old, new, corr, nmt4k_split, nmt4k_label], ...],
                  "nondup": [...]},
     "normal":   {...}}
keyed by the OLD folder the recording sits in.
"""

import os
import re
import sys
import json
import glob
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_merged_manifest as BM

import mne
mne.set_log_level("ERROR")

THRESH = 0.90
SECONDS = 120          # correlate over the first 2 minutes (plenty at 200 Hz)
OUT = "eeg_data/verified_duplicates.json"


def header(path):
    with open(path, "rb") as fh:
        h = fh.read(256)
    return (int(h[236:244].decode("ascii", "replace").strip()),
            float(h[244:252].decode("ascii", "replace").strip()))


def edf_ok(path):
    """True if the file starts with the EDF version field. On this host's copy of
    NMT-Events, all 588 normal EDFs and 10 abnormal ones are unreadable noise."""
    with open(path, "rb") as fh:
        return fh.read(8) == b"0       "


def csv_meta(path):
    """(gender, age, File Start) from the first CSV row, normalised."""
    import csv as _csv
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            r = next(_csv.DictReader(fh))
    except Exception:
        return None
    fs = r.get("File Start") or ""
    try:
        fs = ":".join("%02d" % int(x) for x in fs.strip().split(":")[:3])
    except ValueError:
        pass
    return ((r.get("Gender") or "").strip().lower(),
            (r.get("Age") or "").strip().lower(), fs)


def norm(ch):
    c = ch.upper().replace("EEG", "").strip()
    c = re.split(r"[-\s]", c)[0]
    return c


def load(path):
    r = mne.io.read_raw_edf(path, preload=False, verbose="ERROR")
    sf = r.info["sfreq"]
    n = min(int(SECONDS * sf), r.n_times)
    data = r.get_data(start=0, stop=n)
    return {norm(c): data[i] for i, c in enumerate(r.ch_names)}, sf


def median_corr(pa, pb):
    a, sfa = load(pa)
    b, sfb = load(pb)
    common = [c for c in a if c in b and c not in ("ECG", "EKG")]
    rs = []
    for c in common:
        x, y = a[c], b[c]
        if sfa != sfb:                       # bring both to the lower rate
            k = int(round(max(sfa, sfb) / min(sfa, sfb)))
            if sfa > sfb:
                x = x[::k]
            else:
                y = y[::k]
        n = min(len(x), len(y))
        x, y = x[:n], y[:n]
        if n < 100 or x.std() == 0 or y.std() == 0:
            continue
        rs.append(float(np.corrcoef(x, y)[0, 1]))
    return (float(np.median(rs)) if rs else float("nan")), len(common)


def main():
    nmt4k = {}
    for split in ("train", "evaluation"):
        for lab in ("abnormal", "normal"):
            for p in glob.glob(os.path.join(BM.NMT4K, split, lab, "edf", "*.edf")):
                nmt4k[os.path.basename(p)[:-4]] = (p, split, lab)

    out, allr = {}, []
    for folder in ("abnormal", "normal"):
        dup, nondup = [], []
        for p in sorted(glob.glob(os.path.join(BM.OLD_EDF, folder, "*.edf"))):
            num = os.path.basename(p)[:-4]
            twin = "mh_2020_%07d" % int(num)
            if twin not in nmt4k:
                continue
            q, split, lab = nmt4k[twin]
            if not edf_ok(p):
                # Signal cannot be decoded. Fall back to the annotation CSVs: a
                # true twin carries identical gender, age and File Start (the
                # recording's own clock), which a coincidental id collision won't.
                oc = os.path.join(BM.OLD_CSV, "%d.csv" % int(num))
                tc = os.path.join(BM.NMT4K, split, lab, "annotations", twin + ".csv")
                mo = csv_meta(oc) if os.path.exists(oc) else None
                mt = csv_meta(tc) if os.path.exists(tc) else None
                ok = mo is not None and mo == mt
                row = [num, twin, None, split, lab]
                (dup if ok else nondup).append(row)
                allr.append((float("nan"), False, ok, folder, num, twin, 0))
                print("  %-8s %-7s -> %-16s OLD EDF UNREADABLE  csv-meta %s  %s"
                      % (folder, num, twin, "match" if ok else ("absent" if mo is None or mt is None else "DIFFERS"),
                         "DUP(csv)" if ok else "--"))
                continue
            try:
                same_hdr = header(p) == header(q)
            except Exception:
                same_hdr = False
            try:
                r, nch = median_corr(p, q)
            except Exception as e:
                print("  ! %s vs %s: %s" % (num, twin, e))
                r, nch = float("nan"), 0
            ok = same_hdr and r == r and r >= THRESH
            row = [num, twin, round(r, 4) if r == r else None, split, lab]
            (dup if ok else nondup).append(row)
            allr.append((r, same_hdr, ok, folder, num, twin, nch))
            print("  %-8s %-7s -> %-16s hdr=%-5s r=%.4f ch=%d  %s"
                  % (folder, num, twin, same_hdr, r, nch, "DUP" if ok else "--"))
        out[folder] = {"dup": dup, "nondup": nondup}

    os.makedirs("eeg_data", exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)

    nd = sum(len(v["dup"]) for v in out.values())
    print("\ncandidates %d   verified duplicates %d   (original build: 122 / 116)"
          % (len(allr), nd))
    rs = sorted(x[0] for x in allr if x[0] == x[0])
    print("correlation distribution (sorted):", [round(v, 3) for v in rs])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
