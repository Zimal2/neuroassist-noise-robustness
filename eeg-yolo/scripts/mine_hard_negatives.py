"""
HARD-NEGATIVE MINING FOR THE NO-NEG ARM                            (2026-11-29)
==============================================================================
No-neg (train on annotated recordings only) cleared the bar (+0.026 event F1,
5/5 folds) but fires 3x more on never-read recordings (40 -> 129 det/hour).
SpikeNet2 (Lancet Digit Health 2026 review) cut false positives 52 -> 9/hour
with hard-negative mining. This is that step for us.

Per fold k, leak-free:
  miner      merged4s_noneg_cv{k}: never trained on any never-read window, and
             never saw fold k's test recordings
  candidates the never-read windows that the baseline fold-k TRAIN split holds
             (the ones no-neg dropped), restricted to NMT-4K recordings the
             dataset's readers labelled NORMAL. Old-campaign 'normals' are
             excluded: 21 of 24 later read had events.
  hard       miner fires at conf >= 0.25 on the window
Also lists ARTIFACT windows for the artifact arm: train-split grid windows of
annotated recordings that overlap a CSV 'Artifacts' annotation and no kept-class
event (rendered later by prep_fold_hneg.py --artifacts).

Writes hneg_mining_fold{k}.json (per-window max conf) and hneg_mining_summary.json.
"""
import importlib
import json
import os
import sys

HARD = 0.25
# ROUND 2 (2026-12-01, EEG_MINE_ROUND=2): miner = merged4s_hneg_cv{k} (round-1 model,
# also never saw fold k's test recordings); candidates = the same normal windows
# minus those already picked in round 1; writes hneg2_* files; no artifact list.
ROUND = int(os.environ.get("EEG_MINE_ROUND", "1"))
PFX = "hneg" if ROUND == 1 else "hneg2"
MINER = "noneg" if ROUND == 1 else "hneg"
RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eeg_yolo_runs")


def main():
    folds = [int(x) for x in sys.argv[1:]] or [4, 0, 1, 2, 3]
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    fold_of = json.load(open("eeg_data/merged_folds4s_clean.json"))
    summ = json.load(open(PFX + "_mining_summary.json")) if os.path.exists(PFX + "_mining_summary.json") else {}
    from ultralytics import YOLO
    for k in folds:
        out = PFX + "_mining_fold%d.json" % k
        prev = set(json.load(open("hneg_selected_fold%d.json" % k))["hard"]) if ROUND == 2 else set()
        d = "yolo_dataset_merged4s_clean_fold%d/images/train" % k
        names = sorted(os.listdir(d))
        cand = []
        for n in names:
            rid = n[:n[:-4].rfind("_")]
            r = man.get(rid)
            if r and not r["csv"] and r["source"] == "nmt4k" and r["folder_label"] == "normal" and n not in prev:
                cand.append(n)
        if os.path.exists(out):
            conf = json.load(open(out))
        else:
            model = YOLO(os.path.join(RUNS, "train_yolov8s_merged4s_%s_cv%d" % (MINER, k), "weights", "best.pt"))
            conf = {}
            for i in range(0, len(cand), 64):
                ch = cand[i:i + 64]
                for n, r in zip(ch, model.predict([os.path.join(d, x) for x in ch], conf=0.02, iou=0.6,
                                                  max_det=300, verbose=False, device=0)):
                    conf[n] = round(max(r.boxes.conf.tolist(), default=0.0), 4)
                if i % 6400 == 0:
                    print("  fold %d: %d / %d" % (k, i, len(cand)), flush=True)
            json.dump(conf, open(out, "w"))
        hard = [n for n, c in conf.items() if c >= HARD]
        # artifact windows (train recordings only)
        LW = importlib.import_module(os.environ.get("EEG_LABEL_PARSER", "loadWindows_prefix_20260924"))
        import build_merged_dataset as B
        art = []
        for rid, r in (man.items() if ROUND == 1 else []):
            if not r["csv"] or fold_of.get(rid) == k or rid not in fold_of:
                continue
            try:
                _, ev = LW.parse_csv_events(r["csv"])
            except Exception:
                continue
            a_ev = [e for e in ev if "artifact" in e["label"].lower()]
            k_ev = [e for e in ev if e["label"] in B.GROUP_OF]
            for e in a_ev:
                for w in range(int(e["event_start"] // 4), int(e["event_end"] // 4) + 1):
                    a, b = w * 4.0, w * 4.0 + 4.0
                    if b > r["duration_sec"]:
                        continue
                    if any(x["event_start"] < b and x["event_end"] > a for x in k_ev):
                        continue
                    art.append((rid, w))
        art = sorted(set(art))
        summ[str(k)] = {"candidates": len(cand), "hard@%.2f" % HARD: len(hard),
                        "hard_share": len(hard) / max(len(cand), 1), "hard_recordings": len({h[:h[:-4].rfind('_')] for h in hard}),
                        "artifact_windows": len(art), "artifact_recordings": len({a[0] for a in art}),
                        "train_noneg": sum(1 for n in names if man.get(n[:n[:-4].rfind('_')], {}).get("csv")),
                        "train_baseline": len(names)}
        json.dump({"hard": hard, "artifacts": art}, open(PFX + "_selected_fold%d.json" % k, "w"))
        print("fold %d: %s" % (k, summ[str(k)]), flush=True)
        json.dump(summ, open(PFX + "_mining_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
