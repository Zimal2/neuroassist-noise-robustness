"""Score the neurologist's 50-clip sheet (sheet.csv) vs original labels, baseline and best (hneg)."""
import csv, sys
from collections import defaultdict
K = "neuro_pack_50_analyst/"
kc = {r["clip"]: r for r in csv.DictReader(open(K + "KEY_clips.csv"))}
sh = {r["clip"]: r for r in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "sheet.csv"))}
def norm_type(t):
    t = t.lower()
    return "Epileptiform" if "epilep" in t else "Slowing" if "slow" in t else "Low Voltage" if "low" in t else None
def neuro(r):
    e = r["event_in_shaded_4s"].strip().lower(); t = norm_type(r["event_type"])
    if not e and not r["event_type"].strip(): return None          # not filled
    if e in ("definite", "probable") or (("other" in e) and t): return t or "other"
    return "no"
def model(fn, clip, conf=0.15):
    k = kc[clip]; a, b = float(k["judge_start_in_clip_s"]), float(k["judge_end_in_clip_s"]); best = {}
    for r in csv.DictReader(open(fn)):
        if r["clip"] == clip and float(r["start_s_in_clip"]) < b and float(r["end_s_in_clip"]) > a and float(r["conf"]) >= conf:
            best[r["class"]] = max(best.get(r["class"], 0), float(r["conf"]))
    return best
rows = []
print("%-8s %-12s %-26s %-14s %-24s %-24s" % ("clip", "category", "original reader", "NEUROLOGIST", "baseline >=0.15", "best >=0.15"))
for c in sorted(sh):
    n = neuro(sh[c])
    if n is None: continue
    k = kc[c]; orig = sorted({x.split("[")[0] for x in k["original_labels_in_target"].split(" ") if "[" in x}) or ["-"]
    b, h = model(K + "MODEL_PREDICTIONS_clips.csv", c), model(K + "MODEL_PREDICTIONS_clips_BEST_hneg.csv", c)
    f = lambda d: ", ".join("%s %.2f" % (x, v) for x, v in sorted(d.items(), key=lambda z: -z[1])) or "-"
    print("%-8s %-12s %-26s %-14s %-24s %-24s%s" % (c, k["category"], ",".join(orig), n, f(b), f(h), "  (repeat of %s)" % k["repeat_of"] if k["repeat_of"] else ""))
    rows.append(dict(c=c, n=n, orig=orig != ["-"], b=bool(b), h=bool(h), bt=set(b), ht=set(h), cat=k["category"], rep=k["repeat_of"]))
ev = [r for r in rows if r["n"] != "no"]; no = [r for r in rows if r["n"] == "no"]
print("\nneurologist: %d clips read, %d events, %d no event" % (len(rows), len(ev), len(no)))
for lab, key in (("original reader", "orig"), ("baseline", "b"), ("best (hneg)", "h")):
    tp = sum(r[key] for r in ev); fp = sum(r[key] for r in no)
    print("%-16s finds %2d/%d neuro events (recall %.2f) | flags %2d/%d neuro-normal clips | agreement %d/%d" %
          (lab, tp, len(ev), tp / len(ev), fp, len(no), tp + len(no) - fp, len(rows)))
for lab, key in (("baseline", "bt"), ("best", "ht")):
    print("%-9s right group among found events: %d/%d" % (lab, sum(r["n"] in r[key] for r in ev if r[key]), sum(1 for r in ev if r[key])))
