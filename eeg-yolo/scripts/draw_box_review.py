"""
VISUAL REVIEW: true boxes vs model boxes on test windows            (2026-12-12)
==============================================================================
Model: merged4s_tuev (hneg + TUEV), fold-4 model on fold-4 NMT TEST windows and on
the TUEV eval half (never trained on). Uses cached predictions (no GPU).
  GREEN dashed = true label (annotator)      SOLID colour = model box + confidence
  red Epileptiform, blue Slowing, orange Low Voltage
Same rule as the scores: conf >= 0.15, a true box is FOUND if a model box of any
group overlaps it in time with tIoU >= 0.30.
Sheets (12 random windows each, seed 0) in box_review/:
  NMT_1_hits_<group>, NMT_2_misses_<group>, NMT_3_false_alarms_annotated,
  NMT_4_false_alarms_normal, TUEV_1_hits, TUEV_2_misses, TUEV_3_false_alarms
plus box_review/COUNTS.txt with the totals behind each sheet.
"""
import json, os, pickle, random
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mp
import matplotlib.pyplot as plt
from PIL import Image
import eval_noneg as en
import fold_metrics as F

OUT = "box_review"
CONF, K, N = 0.15, 4, 12
NAMES = F.CLASSES
COL = {0: "#D62728", 1: "#1F77B4", 2: "#FF7F0E"}
CH = ["FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8", "T3", "T4", "T5", "T6",
      "FZ", "PZ", "CZ", "A1", "A2"]
rid = lambda s: s[:s.rfind("_")]


def load(cache):
    c = pickle.load(open(cache, "rb"))
    return c[0] if isinstance(c, tuple) else c


def classify(stubs, pr, lbl):
    hits, miss, fa = {0: [], 1: [], 2: []}, {0: [], 1: [], 2: []}, []
    for s in stubs:
        g = en.load_gt(s, lbl)
        pl = [b for b in pr.get(s, []) if b[1] >= CONF]
        m = F.match(pl, g, F.IOU, False)
        found = {gi for gi, _ in m}
        used = {pj for _, pj in m}
        for gi, (gc, _b) in enumerate(g):
            (hits if gi in found else miss)[gc].append(s)
        if any(j not in used for j in range(len(pl))):
            fa.append(s)
    return hits, miss, fa


def sheet(stubs, title, fn, pr, img, lbl, note=""):
    random.seed(0)
    pick = random.sample(sorted(set(stubs)), min(N, len(set(stubs))))
    if not pick:
        return
    fig, axs = plt.subplots(3, 4, figsize=(24, 19))
    for ax in axs.flat:
        ax.axis("off")
    for ax, s in zip(axs.flat, pick):
        im = Image.open(os.path.join(img, s + ".jpg"))
        W, H = im.size
        ax.imshow(im)
        for gc, (x0, y0, x1, y1) in en.load_gt(s, lbl):
            ax.add_patch(mp.Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False,
                                      ec="#00A000", lw=3, ls="--"))
            ax.text(x0 * W + 3, y1 * H - 6, "TRUE " + NAMES[gc], color="white", fontsize=9,
                    bbox=dict(fc="#00A000", ec="none", pad=1))
        for c, sc, (x0, y0, x1, y1) in pr.get(s, []):
            if sc < CONF:
                continue
            ax.add_patch(mp.Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, ec=COL[c], lw=2.5))
            ax.text(x0 * W + 3, y0 * H + 14, "%s %.2f" % (NAMES[c], sc), color="white", fontsize=9,
                    bbox=dict(fc=COL[c], ec="none", pad=1))
        for i, ch in enumerate(CH):          # row 0 drawn at the bottom
            ax.text(-4, H * (1 - (i * 270 + 270) / (22 * 270)), ch, fontsize=7, ha="right", va="center")
        ax.set_title(s, fontsize=10)
    fig.suptitle("%s\nGREEN dashed = true label   |   solid = model (red Epileptiform, blue Slowing, orange Low Voltage), conf >= %.2f%s"
                 % (title, CONF, note), fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, fn + ".jpg"), dpi=70, pil_kwargs={"quality": 88})
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    man = {r["rec_id"]: r for r in json.load(open("eeg_data/merged_manifest.json"))["recordings"]}
    ann = {k for k, r in man.items() if r["csv"]}
    T = []
    # ---- NMT fold 4 test
    d = "yolo_dataset_merged4s_tuev_clean_fold%d" % K
    img, lbl = os.path.join(d, "images", "test"), os.path.join(d, "labels", "test")
    pr = load("eval_foldcache_rebuild_merged4s_tuev_cv%d.pkl" % K)
    stubs = [os.path.basename(p)[:-4] for p in os.listdir(img)]
    a_st = [s for s in stubs if rid(s) in ann]
    n_st = [s for s in stubs if rid(s) not in ann and man[rid(s)]["source"] == "nmt4k"]
    hits, miss, fa = classify(a_st, pr, lbl)
    T.append("NMT fold-4 test (merged model hneg+TUEV, conf %.2f)" % CONF)
    for c in range(3):
        nh, nm = len(hits[c]), len(miss[c])
        T.append("  %-13s true boxes %6d  found %6d  missed %6d  -> recall %.2f" % (NAMES[c], nh + nm, nh, nm, nh / max(nh + nm, 1)))
        sheet(hits[c], "NMT test - FOUND %s events (%d of %d found)" % (NAMES[c], nh, nh + nm), "NMT_1_hits_%s" % NAMES[c].replace(" ", ""), pr, img, lbl)
        sheet(miss[c], "NMT test - MISSED %s events (%d of %d missed)" % (NAMES[c], nm, nh + nm), "NMT_2_misses_%s" % NAMES[c].replace(" ", ""), pr, img, lbl)
    T.append("  annotated-recording windows with an unmatched model box: %d of %d" % (len(fa), len(a_st)))
    sheet(fa, "NMT test - EXTRA model boxes in abnormal recordings (%d windows) - some may be real unlabelled events" % len(fa),
          "NMT_3_false_alarms_annotated", pr, img, lbl)
    nfa = [s for s in n_st if any(b[1] >= CONF for b in pr.get(s, []))]
    T.append("  NORMAL-recording windows with any model box: %d of %d (%.1f%%)" % (len(nfa), len(n_st), 100 * len(nfa) / max(len(n_st), 1)))
    sheet(nfa, "NMT test - boxes in NORMAL recordings (%d of %d windows)" % (len(nfa), len(n_st)), "NMT_4_false_alarms_normal", pr, img, lbl)
    # ---- TUEV eval half
    meta = {w["stub"]: w for r in json.load(open("tuev_ext/windows.json")) if r["split"] == "eval" for w in r["windows"]}
    img, lbl = "tuev_ext/yolo_dataset/images/test", "tuev_ext/yolo_dataset/labels/test"
    pr = load("tuevtrain_cache/merged4s_tuev_cv%d.pkl" % K)
    st = [s for s in meta if not meta[s]["pled"]]
    hits, miss, fa = classify(st, pr, lbl)
    nh, nm = len(hits[0]), len(miss[0])
    T.append("TUEV eval half (80 recordings never trained on; Epileptiform only)")
    T.append("  Epileptiform  true boxes %6d  found %6d  missed %6d  -> recall %.2f" % (nh + nm, nh, nm, nh / max(nh + nm, 1)))
    T.append("  windows with an unmatched model box: %d of %d" % (len(fa), len(st)))
    note = "  (TUEV labels Epileptiform only)"
    sheet(hits[0], "TUEV test half - FOUND Epileptiform events (%d of %d)" % (nh, nh + nm), "TUEV_1_hits", pr, img, lbl, note)
    sheet(miss[0], "TUEV test half - MISSED Epileptiform events (%d of %d)" % (nm, nh + nm), "TUEV_2_misses", pr, img, lbl, note)
    sheet(fa, "TUEV test half - EXTRA model boxes (%d windows)" % len(fa), "TUEV_3_false_alarms", pr, img, lbl, note)
    open(os.path.join(OUT, "COUNTS.txt"), "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
