"""
REBUILD CHECK - does the rebuilt corpus match the original one?   (2026-11-25)
==============================================================================
The project moved hosts without eeg_data/ or the rendered corpus, and 374 of
the 962 NMT-Events normal EDFs are lost. The corpus was rebuilt from raw EDFs
with the frozen pre-2026-09-24 parser. This compares the rebuild against
numbers recorded on the original host:

  fold-4 test split : 46,299 images, 182 annotated recordings, 852 never-read
                      recordings (271.2 h)              (PROJECT_NOTES 6.2n)
  rendered corpus   : 251,778 windows (232,503 after clipped filter)
  manifest          : 5,456 recordings, 1,189 annotated; 116 duplicate pairs
  clipped           : 271 recordings

The ANNOTATED split is what matters for comparing F1. The lost normals only
remove never-read negatives, so the never-read counts are expected to drop.
Writes check_rebuild_results.json.
"""
import glob
import json
import os
from collections import Counter

ORIG = {"fold4_test_images": 46299, "fold4_annotated_recs": 182,
        "fold4_unread_recs": 852, "manifest_recs": 5456,
        "manifest_annotated": 1189, "dup_pairs": 116, "clipped": 271,
        "windows_total": 251778}


def main():
    out = {}
    man = json.load(open("eeg_data/merged_manifest.json"))["recordings"]
    annotated = {r["rec_id"] for r in man if r["csv"]}
    out["manifest_recs"] = len(man)
    out["manifest_annotated"] = len(annotated)
    out["manifest_by_source"] = dict(Counter(r["source"] for r in man))
    vd = json.load(open("eeg_data/verified_duplicates.json"))
    out["dup_pairs"] = sum(len(v["dup"]) for v in vd.values())
    if os.path.exists("eeg_data/clipped_recordings.json"):
        c = json.load(open("eeg_data/clipped_recordings.json"))
        out["clipped"] = c.get("n", len(c.get("recordings", []))) if isinstance(c, dict) else len(c)
    out["windows_total"] = len(glob.glob("eeg_images_merged4s/*.jpg"))

    for k in range(5):
        d = "yolo_dataset_merged4s_clean_fold%d/images" % k
        row = {}
        for s in ("train", "val", "test"):
            stubs = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(d, s, "*.jpg"))]
            recs = {x[:x.rfind("_")] for x in stubs}
            row[s] = {"images": len(stubs), "recs": len(recs),
                      "annotated_recs": len(recs & annotated),
                      "unread_recs": len(recs - annotated)}
        out["fold%d" % k] = row
    t4 = out["fold4"]["test"]
    out["fold4_test_images"] = t4["images"]
    out["fold4_annotated_recs"] = t4["annotated_recs"]
    out["fold4_unread_recs"] = t4["unread_recs"]

    print("%-24s %10s %10s" % ("quantity", "original", "rebuild"))
    for k, v in ORIG.items():
        r = out.get(k)
        flag = "" if r == v else "   <- differs"
        print("%-24s %10s %10s%s" % (k, v, r, flag))
    print("\nmanifest by source:", out["manifest_by_source"])
    for k in range(5):
        f = out["fold%d" % k]
        print("fold %d  " % k + "  ".join(
            "%s %d img / %d ann / %d unread" % (s, f[s]["images"], f[s]["annotated_recs"],
                                                 f[s]["unread_recs"]) for s in ("train", "val", "test")))
    out["fold4_annotated_split_matches"] = out["fold4_annotated_recs"] == ORIG["fold4_annotated_recs"]
    print("\nfold-4 annotated test split matches original count: %s"
          % out["fold4_annotated_split_matches"])
    json.dump(out, open("check_rebuild_results.json", "w"), indent=1)
    print("wrote check_rebuild_results.json")


if __name__ == "__main__":
    main()
