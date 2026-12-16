"""
BASELINE 5-FOLD SCORE ON THE REBUILT CORPUS                       (2026-11-25)
==============================================================================
Scores merged4s_cv{0..4} (retrained on the rebuilt corpus) with exactly the
code path of eval_noneg_folds.py: conf 0.02 inference, NMS 0.6, max_det 300,
class-agnostic one-to-one matching at temporal IoU >= 0.30, operating point
conf 0.15, annotated test recordings only. Also reports the window-screening
F1 at conf 0.08.

Original-host reference (eval_noneg_folds.log, 2026-10-02), baseline per fold:
  0.5955 / 0.6333 / 0.6124 / 0.6126 / 0.6362   mean 0.6180 +- 0.0168

Uses its own cache names (eval_foldcache_rebuild_<exp>.pkl) so predictions from
the ORIGINAL weights can never be mistaken for the retrained ones.
Writes eval_baseline_folds_results.json and eval_baseline_folds.log.
"""
import json
import statistics

import eval_noneg as en
import eval_noneg_folds as ef

ORIG = [0.5955, 0.6333, 0.6124, 0.6126, 0.6362]


def main():
    man = json.load(open("eeg_data/merged_manifest.json"))
    annotated = {r["rec_id"] for r in man["recordings"] if r["csv"]}
    res, lines = {}, []
    p = lambda s="": (print(s, flush=True), lines.append(s))
    for k in range(5):
        exp = "merged4s_cv%d" % k
        try:
            preds, gts = ef.infer(exp, "yolo_dataset_merged4s_clean_fold%d" % k,
                                  "eval_foldcache_rebuild_%s.pkl" % exp)
        except SystemExit as e:
            p("fold %d: %s" % (k, e))
            continue
        keep = {s for s in gts if s[:s.rfind("_")] in annotated}
        ev = en.score(preds, gts, 0.15, 0.30, keep=keep)
        win = en.score(preds, gts, 0.08, 0.30, keep=keep)
        res[k] = {"F1": ev["F1"], "P": ev["P"], "R": ev["R"],
                  "win_F1@0.08": win["win_F1"], "n_annotated_images": len(keep)}
    p("=" * 70)
    p("BASELINE, REBUILT CORPUS - annotated det F1 (conf 0.15, tIoU>=0.30)")
    p("=" * 70)
    p("fold   rebuild   original   delta |    P      R   win F1@0.08")
    for k, r in sorted(res.items()):
        p("%d      %.4f    %.4f   %+.4f | %.3f  %.3f   %.3f"
          % (k, r["F1"], ORIG[k], r["F1"] - ORIG[k], r["P"], r["R"], r["win_F1@0.08"]))
    if len(res) >= 2:
        f = [r["F1"] for r in res.values()]
        p("\nmean over %d fold(s): %.4f +- %.4f   (original 0.6180 +- 0.0168)"
          % (len(f), statistics.mean(f), statistics.stdev(f)))
    json.dump(res, open("eval_baseline_folds_results.json", "w"), indent=1)
    open("eval_baseline_folds.log", "w").write("\n".join(lines) + "\n")

    # 2026-11-26: the full report - event- AND window-level F1, overall and per
    # group (Epileptiform / Slowing / Low Voltage), plus supporting metrics.
    # Reuses the inference caches written above, so it costs CPU time only.
    import sys
    import fold_metrics
    sys.argv = ["fold_metrics.py", "--all"]
    fold_metrics.main()


if __name__ == "__main__":
    main()
