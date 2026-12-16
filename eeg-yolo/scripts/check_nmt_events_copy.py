"""
INTEGRITY CHECK FOR A COPY OF THE NMT-EVENTS DATASET              (2026-11-26)
==============================================================================
Written after the copy at Zimal_eeg_work/NMT_events turned out to hold 598
unreadable EDFs (all 588 normal + 10 abnormal: no EDF header, contents not EEG).

For every EDF in the copy:
  1. header   - starts with the EDF version field "0       ", header is text
  2. opens    - MNE reads the header (duration, channels, sample rate)
  3. EEG-like - neighbouring 16-bit samples correlate (real EEG ~0.98-0.99;
                the corrupt files gave ~0.00)
Then, for each id that also exists in NMT-4K as mh_2020_<id>:
  4. identity - median channel correlation with the NMT-4K twin (real twins
                0.957-1.000 in the original project)
And for the CSVs: compare against the old copy's CSVs byte-for-byte.

Usage:  python3 check_nmt_events_copy.py <copy root with abnormal/ normal/ csv/>
Writes check_nmt_events_copy_results.json next to this script.
"""
import glob
import hashlib
import json
import os
import sys

import numpy as np
import mne

mne.set_log_level("ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
NMT4K = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT-4K-EEG"
OLD_CSV = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events/csv/SW & SSW CSV Files"
OLD_EDF = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/NMT_events/edf"


def lag1(path):
    with open(path, "rb") as fh:
        fh.seek(8192)
        b = fh.read(400000)
    x = np.frombuffer(b[:len(b) // 2 * 2], "<i2").astype(float)
    if len(x) < 1000 or x.std() == 0:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def check_edf(path):
    out = {"file": os.path.basename(path)}
    with open(path, "rb") as fh:
        h = fh.read(256)
    out["header_ok"] = h[:8] == b"0       "
    out["header_text"] = round(sum(32 <= c < 127 for c in h) / 256, 2)
    try:
        r = mne.io.read_raw_edf(path, preload=False)
        out.update(opens=True, sfreq=r.info["sfreq"], n_ch=len(r.ch_names),
                   dur=round(r.n_times / r.info["sfreq"], 1))
    except Exception as e:
        out.update(opens=False, err=str(e)[:80])
    out["lag1"] = round(lag1(path), 3)
    out["ok"] = bool(out["header_ok"] and out.get("opens") and out["lag1"] > 0.5)
    return out


def norm(ch):
    import re
    return re.split(r"[-\s]", ch.upper().replace("EEG", "").strip())[0]


def twin_corr(a, b, secs=120):
    ra = mne.io.read_raw_edf(a, preload=False)
    rb = mne.io.read_raw_edf(b, preload=False)
    sa, sb = ra.info["sfreq"], rb.info["sfreq"]
    da = {norm(c): x for c, x in zip(ra.ch_names, ra.get_data(stop=min(int(secs * sa), ra.n_times)))}
    db = {norm(c): x for c, x in zip(rb.ch_names, rb.get_data(stop=min(int(secs * sb), rb.n_times)))}
    rs = []
    for c in da:
        if c in db and c not in ("ECG", "EKG"):
            x, y = da[c], db[c]
            if sa != sb:
                k = int(round(max(sa, sb) / min(sa, sb)))
                x, y = (x[::k], y) if sa > sb else (x, y[::k])
            n = min(len(x), len(y))
            if n > 100 and x[:n].std() and y[:n].std():
                rs.append(np.corrcoef(x[:n], y[:n])[0, 1])
    return float(np.median(rs)) if rs else float("nan")


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def main():
    root = sys.argv[1]
    res = {"root": root, "folders": {}}
    nmt4k = {os.path.basename(p)[:-4]: p for p in glob.glob(NMT4K + "/*/*/edf/*.edf")}
    for folder in ("abnormal", "normal"):
        files = sorted(glob.glob(os.path.join(root, folder, "*.edf")))
        rows = [check_edf(p) for p in files]
        bad = [r for r in rows if not r["ok"]]
        twins = []
        for r in rows:
            t = "mh_2020_%07d" % int(r["file"][:-4])
            if t in nmt4k and r["ok"]:
                twins.append((r["file"][:-4], t, round(twin_corr(os.path.join(root, folder, r["file"]), nmt4k[t]), 4)))
        sf = {}
        for r in rows:
            if r.get("opens"):
                sf[r["sfreq"]] = sf.get(r["sfreq"], 0) + 1
        res["folders"][folder] = dict(n=len(rows), n_ok=len(rows) - len(bad), bad=bad,
                                      sfreq=sf, twins=twins,
                                      lag1_median=float(np.nanmedian([r["lag1"] for r in rows])))
        print("\n== %s: %d EDFs, %d pass all checks, %d fail" % (folder, len(rows), len(rows) - len(bad), len(bad)))
        print("   sample rates: %s   median neighbour-sample corr %.3f"
              % (sf, res["folders"][folder]["lag1_median"]))
        for b in bad[:15]:
            print("   FAIL", b)
        tc = [t[2] for t in twins]
        if tc:
            print("   NMT-4K twins: %d   corr min %.3f  median %.3f   below 0.9: %s"
                  % (len(tc), min(tc), float(np.median(tc)), [t for t in twins if t[2] < 0.9]))

    # CSVs vs the old copy. The corrupt old copy was deleted on 2026-11-26 after
    # this comparison ran (113 CSVs byte-identical); skip it when absent.
    if not os.path.isdir(OLD_CSV):
        print("\n(old copy %s not present - CSV/EDF comparison skipped)" % OLD_CSV)
        json.dump(res, open(os.path.join(HERE, "check_nmt_events_copy_results.json"), "w"), indent=1)
        return
    new_csv = {os.path.basename(p): p for p in glob.glob(os.path.join(root, "csv", "*.csv"))}
    old_csv = {os.path.basename(p): p for p in glob.glob(os.path.join(OLD_CSV, "*.csv"))}
    same = [k for k in new_csv if k in old_csv and md5(new_csv[k]) == md5(old_csv[k])]
    diff = [k for k in new_csv if k in old_csv and k not in same]
    res["csv"] = dict(n_new=len(new_csv), n_old=len(old_csv), identical=len(same), differ=diff,
                      only_new=sorted(set(new_csv) - set(old_csv)), only_old=sorted(set(old_csv) - set(new_csv)))
    print("\n== CSVs: new %d, old %d, identical %d, differ %d" % (len(new_csv), len(old_csv), len(same), len(diff)))
    print("   only in new: %s" % res["csv"]["only_new"])
    print("   only in old: %s" % res["csv"]["only_old"])
    if diff:
        print("   differ: %s" % diff[:20])

    # the 103 abnormal EDFs that were readable in the old copy: identical bytes?
    old_ab = {os.path.basename(p): p for p in glob.glob(OLD_EDF + "/Abnormal EDF Files/*.edf")}
    n_same = sum(1 for k, p in old_ab.items() if open(p, "rb").read(8) == b"0       "
                 and os.path.exists(os.path.join(root, "abnormal", k))
                 and md5(p) == md5(os.path.join(root, "abnormal", k)))
    res["old_good_abnormal_identical"] = n_same
    print("\n== old copy's 103 readable abnormal EDFs that are byte-identical in the new copy: %d" % n_same)
    json.dump(res, open(os.path.join(HERE, "check_nmt_events_copy_results.json"), "w"), indent=1)
    print("wrote check_nmt_events_copy_results.json")


if __name__ == "__main__":
    main()
