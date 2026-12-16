"""
NEUROLOGIST PACK v2 - EDFs + window pages + model record          (2026-11-28)
==============================================================================
What the neurologist gets (neuro_pack/ -> neuro_pack_<date>.zip):
  edf/case_XX.edf        30 full recordings, renamed, header de-identified
                         (20 abnormal + 10 normal, all from TEST folds, so the
                         model scoring them never trained on them)
  pages/window_XXXX.png  10 s pages, the 4 s target shaded, 19 channels
  WINDOW_SHEET.csv       one row per page: event in the shaded 4 s?
  CASE_SHEET.csv         one row per EDF: overall normal / abnormal
  FULL_ANNOTATION_SHEET.csv  full event marking for 6 designated short cases
  README.md

What stays with us (neuro_pack_analyst/ -> neuro_pack_ANALYST_KEY_<date>.zip):
  KEY_windows.csv        why each page was picked, original labels in it, and
                         what the model predicted there
  CASES_KEY.csv          case -> recording, label, source, fold, model stats
  MODEL_PREDICTIONS_full.csv   every model detection (conf >= 0.05) over the
                         WHOLE of each recording, absolute seconds + channels
  ORIGINAL_LABELS_full.csv     the original reader's events for each case
  overlays/              the same pages with original labels (green) and model
                         detections (red) drawn on

Window categories (grid windows, model = baseline merged4s_cv<test fold>):
  abnormal EEG  LAB_HIT     labelled event, model finds it
                LAB_MISS    labelled event, model shows nothing there
                UNLAB_FIRE  normal portion (no label within +-2 s), model fires
                UNLAB_QUIET normal portion (no label within +-4 s), model silent
  normal EEG    NORM_FIRE   model fires on a recording read as normal
                NORM_QUIET  model silent
Model input images are rendered with build_merged_dataset.render_window, i.e.
exactly the training renderer, and checked against the cached test predictions.
"""
import csv
import json
import os
import pickle
import random
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

os.environ.setdefault("EEG_LABEL_PARSER", "loadWindows_prefix_20260924")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402

import build_merged_dataset as B  # noqa: E402

mne.set_log_level("ERROR")
HERE = os.path.dirname(os.path.abspath(__file__))
SCR = os.environ.get("NEURO_SCRATCH", "/tmp/claude-1001/-home-ahmadsarmadali-Documents-Zimal-eeg-work-eeg-yolo-main-EEG-WORK/40ef5232-ef14-4130-8c6d-289f5434c7b6/scratchpad/neuro_render")
RUNS = os.path.join(os.path.dirname(HERE), "eeg_yolo_runs")
OUT, KEY = "neuro_pack", "neuro_pack_analyst"
DATE = "2026-11-28"
SEED = 7
N_ABN, N_NORM, N_FULL = 20, 10, 6
PER_ABN = {"LAB_HIT": 2, "LAB_MISS": 2, "UNLAB_FIRE": 2, "UNLAB_QUIET": 2}
PER_NORM = {"NORM_FIRE": 3, "NORM_QUIET": 3}
N_REPEAT = 12
DUR_MIN, DUR_MAX = 300, 1200
PAGE_SEC, WIN = 10.0, 4.0
CLASSES = ["Epileptiform", "Slowing", "Low Voltage"]
PLOT_CH = B.STD_CHANNELS[:19]
NCH = len(B.STD_CHANNELS)


# --------------------------------------------------------------- helpers
def tiou(a, b):
    i = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    u = (a[1] - a[0]) + (b[1] - b[0]) - i
    return i / u if u > 0 else 0.0


def chans_of_box(yc, h):
    lo, hi = yc - h / 2, yc + h / 2
    return [B.STD_CHANNELS[i] for i in range(NCH) if lo <= 1 - (i + 1) / (NCH + 1) <= hi]


def load_signal(edf):
    raw = mne.io.read_raw_edf(edf, preload=True, verbose=False)
    names = {n.strip().upper(): n for n in raw.ch_names}
    raw.pick([names[c] for c in B.STD_CHANNELS])
    if float(raw.info["sfreq"]) != B.TARGET_SFREQ:
        raw.resample(B.TARGET_SFREQ)
    return raw.get_data(units="uV"), float(raw.info["sfreq"])


def render_rec(args):
    """Render every grid window of one recording exactly like training."""
    rid, edf = args
    d = os.path.join(SCR, rid)
    os.makedirs(d, exist_ok=True)
    data, sf = load_signal(edf)
    n = int(data.shape[1] / sf // WIN)
    ws = int(WIN * sf)
    for w in range(n):
        p = os.path.join(d, "w%04d.jpg" % w)
        if not os.path.exists(p):
            s0 = int(round(w * WIN * sf))
            B.render_window(data[:, s0:s0 + ws], p)
    return rid, n


def events_of(rec):
    import importlib
    LW = importlib.import_module(B.LABEL_PARSER)
    if not rec["csv"]:
        return []
    _, parsed = LW.parse_csv_events(rec["csv"])
    return [{"label": e["label"], "group": B.GROUP_OF[e["label"]], "s": e["event_start"],
             "e": e["event_end"], "ch": e["channel"]} for e in parsed if e["label"] in B.GROUP_OF]


def infer_all(recs_by_fold):
    """{fold: [rid]} -> {rid: {widx: [(cls, conf, t_s, t_e, chans)]}} (absolute seconds)."""
    from ultralytics import YOLO
    out = {}
    for k, rids in sorted(recs_by_fold.items()):
        model = YOLO(os.path.join(RUNS, "train_yolov8s_merged4s_cv%d" % k, "weights", "best.pt"))
        for rid in rids:
            d = os.path.join(SCR, rid)
            files = sorted(f for f in os.listdir(d) if f.endswith(".jpg"))
            res = {}
            for i in range(0, len(files), 32):
                ch = [os.path.join(d, f) for f in files[i:i + 32]]
                for f, r in zip(files[i:i + 32], model.predict(ch, conf=0.02, iou=0.6, max_det=300,
                                                                verbose=False, device=0)):
                    w = int(f[1:5])
                    t0 = w * WIN
                    bx = []
                    for (xc, yc, bw, bh), c, s in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist(),
                                                      r.boxes.conf.tolist()):
                        bx.append((int(c), float(s), t0 + WIN * (xc - bw / 2), t0 + WIN * (xc + bw / 2),
                                   chans_of_box(yc, bh)))
                    res[w] = bx
            out[rid] = res
            print("  inferred %s (fold %d): %d windows" % (rid, k, len(files)), flush=True)
    return out


def page_png(path, data, sf, t_target, title, labels=None, preds=None):
    """10 s clinical page, target 4 s shaded. labels/preds: overlay (analyst copy)."""
    dur = data.shape[1] / sf
    p0 = min(max(t_target - (PAGE_SEC - WIN) / 2, 0.0), max(dur - PAGE_SEC, 0.0))
    a, b = int(p0 * sf), int(min(p0 + PAGE_SEC, dur) * sf)
    idx = [B.STD_CHANNELS.index(c) for c in PLOT_CH]
    w = data[idx, a:b]
    step = 6.0 * float(np.median(w.std(axis=1))) or 1.0
    t = np.arange(w.shape[1]) / sf + p0
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.axvspan(t_target, t_target + WIN, color="#FFF3B0", zorder=0)
    ypos = {c: (len(PLOT_CH) - 1 - k) * step for k, c in enumerate(PLOT_CH)}
    for k, c in enumerate(PLOT_CH):
        ax.plot(t, w[k] - w[k].mean() + ypos[c], color="black", linewidth=0.6)
    ax.set_yticks([ypos[c] for c in PLOT_CH])
    ax.set_yticklabels(PLOT_CH)
    ax.set_ylim(-step, len(PLOT_CH) * step)
    ax.set_xlim(p0, p0 + PAGE_SEC)
    ax.set_xticks(np.arange(np.ceil(p0), p0 + PAGE_SEC + 0.01, 1.0))
    ax.grid(axis="x", color="#cccccc", linewidth=0.5)
    ax.set_xlabel("seconds from start of the EDF file   (shaded = the 4 s to judge)")

    def span(chs):
        ys = [ypos[c] for c in chs if c in ypos] or list(ypos.values())
        return min(ys) - step / 2, max(ys) + step / 2

    for (s, e, chs, txt) in (labels or []):
        lo, hi = span(chs)
        ax.add_patch(plt.Rectangle((s, lo), e - s, hi - lo, fill=False, edgecolor="green", linewidth=2))
        ax.text(s, hi, txt, color="green", fontsize=8, va="bottom")
    for (s, e, chs, txt) in (preds or []):
        lo, hi = span(chs)
        ax.add_patch(plt.Rectangle((s, lo), e - s, hi - lo, fill=False, edgecolor="red", linewidth=1.5,
                                   linestyle="--"))
        ax.text(s, lo, txt, color="red", fontsize=8, va="top")
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def deidentify_copy(src, dst, case):
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as fh:
        fh.seek(8)
        fh.write(b"X X X X".ljust(80))
        fh.write(case.encode().ljust(80))


# ------------------------------------------------------------------ main
def main():
    rng = random.Random(SEED)
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    folds = json.load(open("eeg_data/merged_folds4s_clean.json"))
    per = pickle.load(open(os.path.join(os.path.dirname(SCR), "per_rec.pkl"), "rb"))
    lagged = {r["rec"] for r in json.load(open("label_lag_check.json")) if r["shifted"]}

    def ok(r):
        return r["rec_id"] in folds and DUR_MIN <= r["duration_sec"] <= DUR_MAX and r["n_signals"] >= 21

    abn = [r for r in man.values() if r["csv"] and ok(r) and r["rec_id"] in per and per[r["rec_id"]][0] >= 20]
    nor = [r for r in man.values() if not r["csv"] and r["source"] == "nmt4k" and r["folder_label"] == "normal" and ok(r)]
    # abnormal candidates: stratified by the model's per-recording recall, mh_2019 and
    # label-lag-flagged recordings represented
    abn.sort(key=lambda r: per[r["rec_id"]][1] / per[r["rec_id"]][0])
    t = len(abn) // 3
    tiers = [abn[:t], abn[t:2 * t], abn[2 * t:]]
    cand_a = []
    for tr in tiers:
        rng.shuffle(tr)
        cand_a += tr[:12]
    m19 = [r for r in abn if r["rec_id"].startswith("mh_2019") and r not in cand_a]
    rng.shuffle(m19)
    cand_a += m19[:4] + [r for r in abn if r["rec_id"] in lagged and r not in cand_a][:2]
    rng.shuffle(nor)
    cand_n = nor[:24]
    cands = cand_a + cand_n
    print("candidates: %d abnormal, %d normal" % (len(cand_a), len(cand_n)))

    os.makedirs(SCR, exist_ok=True)
    with Pool(3) as pool:
        for rid, n in pool.imap_unordered(render_rec, [(r["rec_id"], r["edf"]) for r in cands]):
            print("  rendered %s: %d windows" % (rid, n), flush=True)
    byf = defaultdict(list)
    for r in cands:
        byf[folds[r["rec_id"]]].append(r["rec_id"])
    pc = os.path.join(SCR, "preds.pkl")
    P = pickle.load(open(pc, "rb")) if os.path.exists(pc) else {}
    todo = {k: [x for x in v if x not in P] for k, v in byf.items()}
    if any(todo.values()):
        P.update(infer_all({k: v for k, v in todo.items() if v}))
        pickle.dump(P, open(pc, "wb"))

    # sanity: our renders reproduce the cached test predictions
    chk = []
    for r in cand_a[:6]:
        rid, k = r["rec_id"], folds[r["rec_id"]]
        cache = pickle.load(open("eval_foldcache_rebuild_merged4s_cv%d.pkl" % k, "rb"))
        cache = cache[0] if isinstance(cache, tuple) else cache
        for w, bx in P[rid].items():
            c = cache.get("%s_w%04d" % (rid, w))
            if c is not None:
                chk.append(abs(max([x[1] for x in bx], default=0) - max([x[1] for x in c], default=0)))
    print("render check vs cached test predictions: %d windows, median |dconf| %.4f, max %.4f"
          % (len(chk), float(np.median(chk)) if chk else -1, max(chk) if chk else -1))
    if not chk or float(np.median(chk)) > 0.01:
        sys.exit("ABORT: renders do not reproduce the training-pipeline predictions")

    # categorise grid windows
    EV = {r["rec_id"]: events_of(r) for r in cands}

    def cats(rec):
        rid = rec["rec_id"]
        ev = EV[rid]
        out = defaultdict(list)
        for w, bx in P[rid].items():
            a, b = w * WIN, w * WIN + WIN
            g = [(max(e["s"], a), min(e["e"], b)) for e in ev if e["s"] < b and e["e"] > a and min(e["e"], b) - max(e["s"], a) >= 0.3]
            near2 = any(e["s"] < b + 2 and e["e"] > a - 2 for e in ev)
            near4 = any(e["s"] < b + 4 and e["e"] > a - 4 for e in ev)
            hi = [x for x in bx if x[1] >= 0.15]
            mx = max([x[1] for x in bx], default=0.0)
            if rec["csv"]:
                if g and any(tiou((x[2], x[3]), gg) >= 0.3 for x in hi for gg in g):
                    out["LAB_HIT"].append(w)
                elif g and not any(x[3] > a and x[2] < b for x in bx if x[1] >= 0.08):
                    out["LAB_MISS"].append(w)
                elif not near2 and mx >= 0.25:
                    out["UNLAB_FIRE"].append(w)
                elif not near4 and mx < 0.05:
                    out["UNLAB_QUIET"].append(w)
            else:
                if mx >= 0.25:
                    out["NORM_FIRE"].append(w)
                elif mx < 0.05:
                    out["NORM_QUIET"].append(w)
        return out

    C = {r["rec_id"]: cats(r) for r in cands}
    fa = [r for r in cand_a if all(len(C[r["rec_id"]][c]) >= n for c, n in PER_ABN.items())]
    # keep the recall tiers, mh_2019 and lag-flagged represented in the final 20
    sel_a, seen = [], set()
    for grp in ([r for r in fa if r["rec_id"] in lagged][:2],
                [r for r in fa if r["rec_id"].startswith("mh_2019")][:5],
                fa):
        for r in grp:
            if len(sel_a) < N_ABN and r["rec_id"] not in seen:
                sel_a.append(r); seen.add(r["rec_id"])
    fire_n = [r for r in cand_n if len(C[r["rec_id"]]["NORM_FIRE"]) >= 3]
    quiet_n = [r for r in cand_n if r not in fire_n and len(C[r["rec_id"]]["NORM_QUIET"]) >= 3]
    sel_n = fire_n[:N_NORM // 2] + quiet_n[:N_NORM - len(fire_n[:N_NORM // 2])]
    sel_n += [r for r in fire_n if r not in sel_n][:N_NORM - len(sel_n)]
    print("selected: %d abnormal (of %d eligible), %d normal (%d with model firing)"
          % (len(sel_a), len(fa), len(sel_n), len([r for r in sel_n if r in fire_n])))
    sel = sel_a + sel_n
    rng.shuffle(sel)
    case = {r["rec_id"]: "case_%02d" % (i + 1) for i, r in enumerate(sel)}
    full = sorted(sel_a, key=lambda r: r["duration_sec"])[:N_FULL - 2] + \
        sorted(sel_n, key=lambda r: r["duration_sec"])[:2]
    full_ids = {r["rec_id"] for r in full}

    # pick windows, spaced >= 3 windows apart
    picks = []
    for r in sel:
        rid = r["rec_id"]
        quota = PER_ABN if r["csv"] else PER_NORM
        used = []
        for c, n in quota.items():
            pool_ = C[rid][c][:]
            rng.shuffle(pool_)
            got = 0
            for w in pool_:
                if got >= n:
                    break
                if all(abs(w - u) >= 3 for u in used):
                    used.append(w); got += 1
                    picks.append({"rec": rid, "w": w, "cat": c})
    rng.shuffle(picks)
    reps = rng.sample(range(len(picks)), N_REPEAT)
    for j in reps:
        q = dict(picks[j]); q["repeat"] = True
        picks.insert(rng.randrange(len(picks) + 1), q)
    for i, q in enumerate(picks, 1):
        q["id"] = "window_%04d" % i
    first = {}
    for q in picks:
        k_ = (q["rec"], q["w"])
        q["repeat_of"] = first.get(k_, "")
        first.setdefault(k_, q["id"])

    # ---- write
    for d in (OUT, KEY):
        if os.path.isdir(d):
            shutil.rmtree(d)
    for d in (OUT + "/edf", OUT + "/pages", KEY + "/overlays"):
        os.makedirs(d)
    for r in sel:
        deidentify_copy(r["edf"], os.path.join(OUT, "edf", case[r["rec_id"]] + ".edf"), case[r["rec_id"]])

    sig = {}
    kw = []
    for q in sorted(picks, key=lambda q: q["rec"]):
        rid = q["rec"]
        if rid not in sig:
            sig = {rid: load_signal(man[rid]["edf"])}
        data, sf = sig[rid]
        t0 = q["w"] * WIN
        title = "%s      %s.edf      judge %.1f - %.1f s" % (q["id"], case[rid], t0, t0 + WIN)
        page_png(os.path.join(OUT, "pages", q["id"] + ".png"), data, sf, t0, title)
        p0, p1 = t0 - 3, t0 + 7
        labs = [(e["s"], e["e"], [c.split("-")[0].upper() for c in str(e["ch"]).split()], e["group"])
                for e in EV[rid] if e["s"] < p1 and e["e"] > p0]
        prs = [(x[2], x[3], x[4], "%s %.2f" % (CLASSES[x[0]], x[1]))
               for w in range(int(p0 // WIN), int(p1 // WIN) + 1) for x in P[rid].get(w, []) if x[1] >= 0.15]
        page_png(os.path.join(KEY, "overlays", q["id"] + ".png"), data, sf, t0,
                 title + "   [green = original reader, red = model >= 0.15]", labs, prs)
        a, b = t0, t0 + WIN
        bx = P[rid].get(q["w"], [])
        kw.append({"window_id": q["id"], "repeat_of": q["repeat_of"], "case": case[rid], "rec_id": rid,
                   "recording_label": man[rid]["folder_label"], "source": man[rid]["source"],
                   "test_fold": folds[rid], "category": q["cat"], "target_start_s": a, "target_end_s": b,
                   "original_labels_in_target": "; ".join("%s[%s] %.2f-%.2f %s" % (e["group"], e["label"], e["s"], e["e"], e["ch"])
                                                          for e in EV[rid] if e["s"] < b and e["e"] > a),
                   "model_max_conf": round(max([x[1] for x in bx], default=0.0), 3),
                   "model_window_flag@0.08": int(any(x[1] >= 0.08 for x in bx)),
                   "model_detections@0.15": "; ".join("%s %.2f %.2f-%.2f %s" % (CLASSES[x[0]], x[1], x[2], x[3], " ".join(x[4]))
                                                     for x in sorted(bx, key=lambda x: -x[1]) if x[1] >= 0.15),
                   "model_boxes@0.02": len(bx)})
    kw.sort(key=lambda r: r["window_id"])

    def wcsv(path, rows, fields=None):
        fields = fields or list(rows[0].keys())
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    wcsv(KEY + "/KEY_windows.csv", kw)
    wcsv(OUT + "/WINDOW_SHEET.csv", [{"window_id": r["window_id"], "edf_file": r["case"] + ".edf",
                                       "judge_start_s": r["target_start_s"], "judge_end_s": r["target_end_s"],
                                       "event_in_shaded_4s": "", "event_type": "", "onset_s": "", "offset_s": "",
                                       "channels": "", "confidence": "", "comments": ""} for r in kw])
    srt = sorted(sel, key=lambda r: case[r["rec_id"]])
    wcsv(OUT + "/CASE_SHEET.csv", [{"edf_file": case[r["rec_id"]] + ".edf",
                                     "duration_min": round(r["duration_sec"] / 60, 1),
                                     "full_annotation_requested": "YES" if r["rec_id"] in full_ids else "",
                                     "overall_eeg": "", "main_findings": "", "confidence": "", "comments": ""}
                                    for r in srt])
    wcsv(OUT + "/FULL_ANNOTATION_SHEET.csv", [{"edf_file": case[r["rec_id"]] + ".edf", "onset_s": "", "offset_s": "",
                                                "channels": "", "event_type": "", "confidence": "", "comments": ""}
                                               for r in sorted(full, key=lambda r: case[r["rec_id"]])])
    ck, mp, ol = [], [], []
    for r in srt:
        rid = r["rec_id"]
        n_w = len(P[rid])
        dets = [x for w in P[rid].values() for x in w]
        hi = [x for x in dets if x[1] >= 0.15]
        ev = EV[rid]
        gt = [(e["s"], e["e"]) for e in ev]
        used, tp = set(), 0
        for g in gt:
            best = max(((tiou((x[2], x[3]), g), j) for j, x in enumerate(hi) if j not in used), default=(0, -1))
            if best[0] >= 0.3:
                used.add(best[1]); tp += 1
        P_, R_ = (tp / len(hi) if hi else 0.0), (tp / len(gt) if gt else 0.0)
        ck.append({"case": case[rid], "rec_id": rid, "recording_label": r["folder_label"], "source": r["source"],
                   "site": "_".join(rid.split("_")[:2]), "test_fold": folds[rid], "duration_min": round(r["duration_sec"] / 60, 1),
                   "full_annotation_requested": int(rid in full_ids), "n_original_events": len(ev),
                   "model_detections_per_hour@0.15": round(len(hi) / (n_w * WIN / 3600), 1),
                   "model_windows_flagged@0.08_pct": round(100 * sum(1 for w in P[rid].values() if any(x[1] >= 0.08 for x in w)) / max(n_w, 1), 1),
                   "model_vs_original_recall": round(R_, 3) if gt else "", "model_vs_original_precision": round(P_, 3) if gt else "",
                   "label_lag_flagged": int(rid in lagged)})
        for x in sorted(dets, key=lambda x: x[2]):
            if x[1] >= 0.05:
                mp.append({"case": case[rid], "rec_id": rid, "class": CLASSES[x[0]], "conf": round(x[1], 3),
                           "start_s": round(x[2], 2), "end_s": round(x[3], 2), "channels": " ".join(x[4])})
        for e in ev:
            ol.append({"case": case[rid], "rec_id": rid, "group": e["group"], "label": e["label"],
                       "start_s": round(e["s"], 2), "end_s": round(e["e"], 2), "channels": e["ch"]})
    wcsv(KEY + "/CASES_KEY.csv", ck)
    wcsv(KEY + "/MODEL_PREDICTIONS_full.csv", mp)
    wcsv(KEY + "/ORIGINAL_LABELS_full.csv", ol)
    json.dump({"date": DATE, "seed": SEED, "model": "baseline yolov8s merged4s_cv<test fold> (new data version)",
               "categories": dict(Counter(q["cat"] for q in picks)), "n_pages": len(picks),
               "n_repeats": N_REPEAT, "full_annotation_cases": sorted(case[x] for x in full_ids)},
              open(KEY + "/pack_summary.json", "w"), indent=1)
    print("pages %d (%s), cases %d, full-annotation %s"
          % (len(picks), dict(Counter(q["cat"] for q in picks)), len(sel), sorted(case[x] for x in full_ids)))


if __name__ == "__main__":
    main()
