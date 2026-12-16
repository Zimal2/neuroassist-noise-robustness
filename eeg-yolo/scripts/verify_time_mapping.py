"""
TIME->PIXEL REGRESSION CHECK FOR THE 4-SECOND BUILD
===================================================
Independent of build_merged_dataset: re-derives every box from the source CSV
and compares it against the label file actually written to disk. Catches an
off-by-one window index, a wrong w0 for event-centred windows, a sample-grid
rounding slip, or a class-id mismatch - i.e. exactly the "is the event at the
right time" question.

For each window it recovers w0 from the stub/annotation, finds the events that
overlap [w0, w0+WINDOW_SEC), and recomputes (class, xc, width). Reports the
worst disagreement in SECONDS and in PIXELS at 640.

Usage:
    python3 verify_time_mapping.py                # whatever the last build wrote
    python3 verify_time_mapping.py --limit 3000
"""

import argparse
import collections
import json
import os

import build_merged_dataset as B
import loadWindows as LW

PX = 640.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default=B.OUT_ANN)
    ap.add_argument("--labels", default=B.OUT_LABELS)
    ap.add_argument("--limit", type=int, default=0, help="0 = every window")
    args = ap.parse_args()

    A = json.load(open(args.ann))
    W = float(A["window_sec"])
    wins = A["windows"]
    if args.limit:
        wins = wins[:args.limit]
    print("annotations : %s  (%d windows, window_sec=%g)" % (args.ann, len(wins), W))

    man = {r["rec_id"]: r for r in json.load(open(B.MANIFEST))["recordings"]}
    ev_cache = {}

    def events_for(rid):
        if rid not in ev_cache:
            rec = man[rid]
            evs = []
            if rec.get("csv"):
                try:
                    _, parsed = LW.parse_csv_events(rec["csv"])
                    evs = [e for e in parsed if e["label"] in B.GROUP_OF]
                except Exception:
                    evs = []
            ev_cache[rid] = evs
        return ev_cache[rid]

    worst_x = worst_w = 0.0
    worst_stub = ""
    n_box = n_win = 0
    mismatch = collections.Counter()
    missing = []

    for w in wins:
        path = os.path.join(args.labels, w["stub"] + ".txt")
        if not os.path.exists(path):
            missing.append(w["stub"])
            continue
        n_win += 1
        got = []
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    p = line.split()
                    got.append((int(p[0]), float(p[1]), float(p[3])))

        w0 = w["t0"]
        w1 = w0 + W
        exp = []
        for e in events_for(w["rec_id"]):
            if not (e["event_start"] < w1 and e["event_end"] > w0):
                continue
            st = max(0.0, e["event_start"] - w0)
            en = min(W, e["event_end"] - w0)
            if en - st < B.MIN_BOX_SEC:
                continue
            exp.append((B.CLASS_MAP[B.GROUP_OF[e["label"]]],
                        min(max(((st + en) / 2) / W, 0.0), 1.0),
                        min(max((en - st) / W, 0.0), 1.0)))

        if len(got) != len(exp):
            mismatch["box count %d!=%d" % (len(got), len(exp))] += 1
            continue

        # same order as the writer, so compare positionally
        for (gc, gx, gw), (ec, ex, ew) in zip(got, exp):
            n_box += 1
            if gc != ec:
                mismatch["class id"] += 1
                continue
            if abs(gx - ex) > worst_x:
                worst_x, worst_stub = abs(gx - ex), w["stub"]
            worst_w = max(worst_w, abs(gw - ew))

    print("\nwindows checked : %d   boxes checked : %d" % (n_win, n_box))
    if missing:
        print("MISSING label files: %d  e.g. %s" % (len(missing), missing[:3]))
    if mismatch:
        print("MISMATCHES:")
        for k, v in mismatch.most_common():
            print("   %-24s %d" % (k, v))
    print("\nworst |dx_centre| : %.3e of width  = %.4f s  = %.4f px @640"
          % (worst_x, worst_x * W, worst_x * PX))
    print("worst |dwidth|    : %.3e of width  = %.4f s  = %.4f px @640"
          % (worst_w, worst_w * W, worst_w * PX))
    print("worst stub        : %s" % worst_stub)

    ok = not missing and not mismatch and worst_x * PX < 0.01 and worst_w * PX < 0.01
    print("\n%s" % ("PASS - boxes reproduce the CSV exactly" if ok
                    else "FAIL - investigate before rendering the full corpus"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
