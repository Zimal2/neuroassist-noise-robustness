"""
RENDER THE NEGATIVE-SET AUDIT QUEUE FOR BLIND CLINICAL REVIEW
=============================================================
Adapted from render_review_windows.py - same blinding discipline, different
input (audit_queue.csv) and output (audit_windows/), so the existing clinical
package in review_windows/ is untouched.

The reader is asked whether an EVENT IS PRESENT in each window. They are not
told that every window is one some model fired on, nor which model, nor that
any of these recordings were never annotated.
=============================================================
Turns review_queue.csv into images a neurologist can actually judge.

BLINDING IS THE POINT. Category A ("model sure, reader marked nothing") is
justified by the model beating a second expert 6x - but that is a hypothesis,
not a fact. Showing the model's box, its verdict, or even the category in the
filename would anchor the reader toward agreeing with the model and destroy the
consensus value. So:

  * the image shows the waveform ONLY - channel names, seconds axis, nothing else
  * filenames are sequential and meaningless (review_0001.png)
  * the reviewer's sheet has no category, no score, no model output
  * the analyst key that maps id -> category/model verdict is a SEPARATE file
    the reviewer is not given

Windows are shuffled with a fixed seed so categories are not clustered in the
review order either.

Usage:  python3 render_review_windows.py
Output: review_windows/   (images + REVIEW_SHEET.csv + KEY_analyst_only.csv)
"""
import csv, json, os, random, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

OUT = "audit_windows"
WINDOW_SEC = 4.0
PLOT_CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
           "F7", "F8", "T3", "T4", "T5", "T6", "FZ", "PZ", "CZ"]


def main():
    rows = list(csv.DictReader(open("audit_queue.csv")))
    # Category C rows come from the reader-vs-reader comparison and carry no
    # window stub, only a recording and a time. Dropping them silently removed
    # the ENTIRE highest-value category (genuine ground-truth uncertainty) from
    # the package. Render a 4 s window centred on the disputed event instead.
    for r in rows:
        if not r["stub"]:
            r["stub"] = "(from reader disagreement)"
            r["t0"] = max(0.0, float(r["t0"]) - WINDOW_SEC / 2)
    # Shuffle, then assign review ids IMMEDIATELY - rendering is grouped by
    # recording for EDF-loading efficiency, and assigning ids during that loop
    # would put three windows from the same patient at consecutive ids, which
    # is its own anchoring cue.
    random.Random(0).shuffle(rows)
    for i, r in enumerate(rows, 1):
        r["_rid"] = "review_%04d" % i
    man = {r["rec_id"]: r for r in
           json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    # Preserve hand-written docs across re-renders - rmtree already destroyed
    # README.md once.
    keep = {}
    for f in ("README.md", "ANALYSIS_PLAN.md"):
        fp = os.path.join(OUT, f)
        if os.path.exists(fp):
            keep[f] = open(fp, "rb").read()
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    for f, data in keep.items():
        open(os.path.join(OUT, f), "wb").write(data)

    sheet, key = [], []
    by_rec = {}
    for r in rows:
        by_rec.setdefault(r["rec"], []).append(r)

    n = 0
    for rec, items in by_rec.items():
        m = man.get(rec)
        if not m:
            continue
        try:
            raw = mne.io.read_raw_edf(m["edf"], preload=True, verbose="ERROR")
        except Exception:
            continue
        names = [c.strip().upper() for c in raw.ch_names]
        if not all(c in names for c in PLOT_CH):
            continue
        idx = [names.index(c) for c in PLOT_CH]
        sf = raw.info["sfreq"]
        D = raw.get_data(picks=idx)
        for r in items:
            t0 = float(r["t0"])
            a, b = int(t0 * sf), int((t0 + WINDOW_SEC) * sf)
            if b > D.shape[1]:
                continue
            w = D[:, a:b]
            n += 1
            rid = r["_rid"]
            step = 6.0 * float(np.median(w.std(axis=1)))
            t = np.arange(w.shape[1]) / sf + t0
            fig, ax = plt.subplots(figsize=(14, 9))
            for k in range(len(PLOT_CH)):
                ax.plot(t, w[k] + (len(PLOT_CH) - 1 - k) * step, lw=0.7, color="#222222")
            ax.set_yticks([(len(PLOT_CH) - 1 - k) * step for k in range(len(PLOT_CH))])
            ax.set_yticklabels(PLOT_CH, fontsize=9)
            ax.set_ylim(-step, len(PLOT_CH) * step)
            ax.set_xlim(t0, t0 + WINDOW_SEC)
            ax.grid(axis="x", alpha=0.3)
            # NOTHING identifying: no class, no score, no category, no box
            ax.set_title("%s     4-second window" % rid, fontsize=12, fontweight="bold")
            ax.set_xlabel("seconds from start of recording        "
                          "(amplitude in the corpora's normalised units, not microvolts)")
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, rid + ".png"), dpi=100)
            plt.close(fig)
            sheet.append({"review_id": rid, "verdict": "", "event_type": "",
                          "confidence": "", "comments": ""})
            key.append({"review_id": rid, "kind": r["kind"], "model_score": r["score"],
                        "rec": rec, "stub": r["stub"], "t0": r["t0"],
                        "model_or_reader_class": r["cls"], "note": r["note"]})
        del raw, D
        print("  %s: %d windows" % (rec, len(items)), flush=True)

    with open(os.path.join(OUT, "REVIEW_SHEET.csv"), "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["review_id", "verdict", "event_type",
                                            "confidence", "comments"])
        w_.writeheader(); w_.writerows(sheet)
    with open(os.path.join(OUT, "KEY_analyst_only.csv"), "w", newline="") as fh:
        w_ = csv.DictWriter(fh, fieldnames=["review_id", "kind", "model_score", "rec",
                                            "stub", "t0", "model_or_reader_class", "note"])
        w_.writeheader(); w_.writerows(key)
    print("\nrendered %d windows -> %s/" % (n, OUT))
    print("  REVIEW_SHEET.csv     -> give to the clinician")
    print("  KEY_analyst_only.csv -> DO NOT give to the clinician")


if __name__ == "__main__":
    main()
