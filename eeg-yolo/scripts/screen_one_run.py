"""
SCORE ONE RUN, so a hopeless arm can be abandoned after 1 seed not 3.
=====================================================================
Prints the annotated detection F1 of a single experiment, using exactly the
code path eval_render_seeds.py uses (conf 0.15, temporal IoU >= 0.30, same
inference settings), so the number is directly comparable.

THIS IS A STOPPING RULE, NEVER A CLAIMING RULE. One seed can never establish
that a change works - the bar is still +0.020 on 3 seeds (SS 6.2j). It can only
establish that a change is not going to get there.

Exit code 0 = keep going, 3 = stop this arm.

Usage:  python3 screen_one_run.py <exp> <dataset_dir> <min_F1> [imgsz]
"""
import sys
import json
import eval_noneg as en
import eval_render_seeds as R

exp, dset, floor = sys.argv[1], sys.argv[2], float(sys.argv[3])
imgsz = int(sys.argv[4]) if len(sys.argv) > 4 else 640

preds, gts = R.infer(exp, dset, None, imgsz)
man = json.load(open(en.MANIFEST))
ann = {r["rec_id"] for r in man["recordings"] if r["csv"]}
keep = {s for s in gts if s[:s.rfind("_")] in ann}
r = en.score(preds, gts, 0.15, 0.3, keep=keep)

ok = r["F1"] >= floor
print("=" * 66)
print("ONE-SEED SCREEN: %s" % exp)
print("=" * 66)
print("  annotated det F1  %.4f   (P %.3f  R %.3f)" % (r["F1"], r["P"], r["R"]))
print("  baseline 3-seed   0.6267")
print("  screen floor      %.4f  (halfway to the +0.020 bar)" % floor)
print("  VERDICT: %s" % ("CONTINUE to seeds 101/202" if ok else
                         "STOP - one seed this low cannot reach the bar on three"))
print("=" * 66)
sys.exit(0 if ok else 3)
