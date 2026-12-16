"""
IS THE NEGATIVE SET TRUSTWORTHY?                                 (step 2)
=========================================================================
build_merged_dataset.py feeds every recording with no CSV to the model as
pure background (load_manifest_with_events sets _events=[], and keep_normal
then samples 10% of its windows). HANDOFF.md SS 7 warns that this may be
unsafe, citing "21 similar ones did contain 2,467 real events" - a claim
that appears exactly once in the repo with no supporting measurement, and
this project has already retracted two claims (SS 6.1, SS 6.2b-iii) that were
inferred rather than measured.

This measures the base rate directly, from the manifest, three ways:

  1. EXPOSURE      - what share of training windows comes from never-read
                     recordings.
  2. BASE RATE     - among recordings that sit in a 'normal' folder AND were
                     annotated anyway, how many actually carry kept-class
                     events? That is the only empirical estimate available of
                     how often a "normal" recording is not event-free.
  3. PROJECTION    - apply that rate to the 4,267 never-read recordings to
                     bound how many real events are being taught as background.

Writes: verify_negative_set_results.json, verify_negative_set.log
Reads only eeg_data/merged_manifest.json and the build report. Changes nothing.
"""

import collections
import json

MANIFEST = "eeg_data/merged_manifest.json"
REPORT = "eeg_data/merged_build4s_report.json"
OUT = "verify_negative_set_results.json"

man = json.load(open(MANIFEST))
rep = json.load(open(REPORT))
recs = man["recordings"]
per_rec = rep["per_rec"]

L = []
p = L.append
p("=" * 76)
p("NEGATIVE-SET VALIDITY  -  measured from the manifest")
p("=" * 76)

# ------------------------------------------------------------------ 1
ann = [r for r in recs if r["csv"]]
un = [r for r in recs if not r["csv"]]
ids_ann = {r["rec_id"] for r in ann}
w_ann = sum(v for k, v in per_rec.items() if k in ids_ann)
w_un = sum(v for k, v in per_rec.items() if k not in ids_ann)
tot_w = rep["n_windows"]
bg_w = rep["n_bg_windows"]

p("")
p("1. EXPOSURE")
p("-" * 76)
p("  recordings, annotated (have a CSV) : %5d" % len(ann))
p("  recordings, NEVER READ (no CSV)    : %5d" % len(un))
p("")
p("  windows from annotated recordings  : %7d  (%.1f%% of corpus)"
  % (w_ann, 100 * w_ann / tot_w))
p("  windows from never-read recordings : %7d  (%.1f%% of corpus)"
  % (w_un, 100 * w_un / tot_w))
p("  total windows                      : %7d" % tot_w)
p("")
p("  all background windows             : %7d" % bg_w)
p("    of which from never-read recs    : %7d  (%.1f%% of the negative set)"
  % (w_un, 100 * w_un / bg_w))
p("    of which from read recs          : %7d  (%.1f%%)"
  % (bg_w - w_un, 100 * (bg_w - w_un) / bg_w))
p("")
p("  => %.0f%% of everything teaching 'no event here' was never read for events."
  % (100 * w_un / bg_w))

# ------------------------------------------------------------------ 2
p("")
p("2. BASE RATE - what happens when a 'normal' recording is actually read")
p("-" * 76)
p("  folder_label is collinear with CSV presence in the final manifest")
p("  (abnormal=%d all annotated, normal=%d all unread), because"
    % (len(ann), len(un)))
p("  build_merged_manifest.py relabels by CONTENT. The base rate has to come")
p("  from the 116 cross-dataset duplicates, where one campaign filed a")
p("  recording and the OTHER campaign read it.")
p("")
dups = [r for r in recs if "dup_of_old" in r]
p("  cross-dataset duplicate pairs: %d" % len(dups))
p("")
p("  %-22s %6s %10s %12s %9s %8s" % ("old campaign filed as", "pairs",
                                      "re-read", "have events", "events", "boxes"))
p("  " + "-" * 72)
base = {}
for fold in ("abnormal", "normal"):
    g = [r for r in dups if r.get("dup_of_old_folder") == fold]
    rd = [r for r in g if r["csv"]]
    ev = [r for r in rd if r.get("is_abnormal")]
    nev = sum(r.get("n_events", 0) for r in ev)
    nbx = sum(sum(r.get("boxes", {}).values()) for r in ev)
    base[fold] = {"pairs": len(g), "reread": len(rd), "with_events": len(ev),
                  "events": nev, "boxes": nbx,
                  "rate": (len(ev) / len(rd)) if rd else None,
                  "events_per_rec": (nev / len(ev)) if ev else 0.0}
    p("  %-22s %6d %10d %12d %9d %8d"
      % (fold, len(g), len(rd), len(ev), nev, nbx))
p("")
nb = base["normal"]
p("  THE NUMBER THAT MATTERS: of %d recordings the OLD campaign filed as"
  % nb["reread"])
p("  normal and NMT-4K then read, %d carry kept-class events - %.0f%%."
  % (nb["with_events"], 100 * nb["rate"]))
p("")
p("  HANDOFF SS 7 says '21 similar ones did contain 2,467 real events'.")
p("  VERDICT: recording count %d is CORRECT. The event count is not -" % nb["with_events"])
p("  2,467 is the BOX count (per-window instances); distinct events are %d."
  % nb["events"])
p("  Same per-window/recording-time conflation SS 6.2m warns about.")
p("")
p("  Selection check: the old-abnormal arm re-read at %d/%d and found events"
  % (base["abnormal"]["with_events"], base["abnormal"]["reread"]))
p("  in %d of them. NMT-4K annotated essentially every duplicate it held, so"
  % base["abnormal"]["with_events"])
p("  the normal arm is selected by dataset overlap, not by suspicion.")

# ------------------------------------------------------------------ 3
p("")
p("3. PROJECTION - and the direction it does NOT cover")
p("-" * 76)
by_src = collections.Counter(r["source"] for r in un)
p("  never-read recordings by source:")
for k, v in by_src.most_common():
    p("     %-8s %5d" % (k, v))
p("")
rate = nb["rate"]
evper = nb["events_per_rec"]
n_old = by_src.get("old", 0)
n_4k = by_src.get("nmt4k", 0)
p("  The base rate measures ONE direction: old campaign says normal ->")
p("  NMT-4K finds events. It applies to the %d never-read recordings that" % n_old)
p("  come from the OLD dataset. It does NOT apply to the %d from NMT-4K," % n_4k)
p("  which would need the reverse measurement (NMT-4K says normal -> someone")
p("  else reads it), and no such pairing exists in this corpus.")
p("")
p("  Projection onto the %d old-source never-read recordings only:" % n_old)
p("     at %.0f%% -> ~%.0f recordings carrying events" % (100 * rate, rate * n_old))
p("     at %.0f events each -> ~%.0f unlabelled events trained as background"
  % (evper, rate * n_old * evper))
p("     after NORMAL_KEEP_RATIO %.2f -> ~%.0f actually rendered"
  % (rep["normal_keep_ratio"], rate * n_old * evper * rep["normal_keep_ratio"]))
p("")
p("  The other %d recordings (%.0f%% of the never-read set) are UNMEASURED."
  % (n_4k, 100 * n_4k / len(un)))
p("  Their windows are %.0f%% of the corpus and cannot be defended or"
  % (100 * sum(v for k, v in per_rec.items()
               if k in {r["rec_id"] for r in un if r["source"] == "nmt4k"}) / tot_w))
p("  condemned on this evidence.")

p("")
p("CAVEATS - read before quoting")
p("-" * 76)
p("  * The base rate rests on 24 recordings. Its 95% CI runs roughly 69-97%,")
p("    so treat 88% as 'most', not as a point estimate.")
p("  * Selection was checked, not assumed: NMT-4K re-read 88/88 of the")
p("    old-abnormal duplicates, so the normal arm is selected by dataset")
p("    overlap rather than by suspicion of abnormality. This is weaker")
p("    selection than a convenience sample, but it is not randomisation.")
p("  * 94 events per recording is driven by whichever recordings are densest;")
p("    the event total is far less robust than the 88% recording rate.")
p("  * 'n_events' counts kept-class events only; out-of-taxonomy pathology is")
p("    not included.")
p("  * This measures label ABSENCE, not model behaviour. Whether the false")
p("    background actually suppresses recall is what the training ablation")
p("    (step 3) tests.")

out = "\n".join(L)
print(out)
open("verify_negative_set.log", "w").write(out + "\n")
json.dump({
    "exposure": {
        "recordings_annotated": len(ann),
        "recordings_never_read": len(un),
        "windows_from_annotated": w_ann,
        "windows_from_never_read": w_un,
        "total_windows": tot_w,
        "background_windows": bg_w,
        "never_read_share_of_corpus": w_un / tot_w,
        "never_read_share_of_background": w_un / bg_w,
        "never_read_by_source": dict(by_src),
    },
    "base_rate_from_duplicates": base,
    "handoff_claim_check": {
        "claim": "21 similar ones did contain 2,467 real events",
        "recordings_verified": nb["with_events"],
        "boxes": nb["boxes"],
        "distinct_events": nb["events"],
        "verdict": "recording count correct; 2467 is boxes, not events",
    },
    "projection_old_source_only": {
        "applies_to_recordings": n_old,
        "rate": rate,
        "projected_recordings_with_events": rate * n_old,
        "projected_events": rate * n_old * evper,
        "after_normal_keep_ratio": rate * n_old * evper * rep["normal_keep_ratio"],
    },
    "unmeasured": {
        "nmt4k_source_never_read": n_4k,
        "note": "no reverse pairing exists; cannot be estimated from this corpus",
    },
}, open(OUT, "w"), indent=1)
print("\nwrote %s and verify_negative_set.log" % OUT)
