"""Start-to-finish comparison of the 25-epoch yolov8s / yolov8m pair.

Answers the question the 12-epoch pair could only answer partially: is
"model size is not a lever" (PROJECT_NOTES 6.2g) still true when neither model
is stopped before its curve has turned over?
"""
import csv, json, os, statistics

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
PAIR = [("yolov8s", "merged4s_long_s_cv4"), ("yolov8m", "merged4s_long_m_cv4")]
NOISE_SD = 0.012   # measured seed-to-seed sd, PROJECT_NOTES; 1 run resolves ~2 sd


def curve(model, exp):
    p = f"{RUNS}/train_{model}_{exp}/results.csv"
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]


def main():
    cs = {m: curve(m, e) for m, e in PAIR}
    n = min((len(c) for c in cs.values()), default=0)
    if n == 0:
        print("no results yet"); return

    print(f"{'epoch':>5}  {'yolov8s':>9}  {'yolov8m':>9}  {'delta':>8}")
    print("-" * 38)
    deltas = []
    for i in range(n):
        s = float(cs["yolov8s"][i]["metrics/mAP50(B)"])
        m = float(cs["yolov8m"][i]["metrics/mAP50(B)"])
        deltas.append(m - s)
        print(f"{i+1:>5}  {s:>9.4f}  {m:>9.4f}  {m-s:>+8.4f}")

    print()
    for model, exp in PAIR:
        c = cs[model]
        best = max(range(len(c)), key=lambda i: float(c[i]["metrics/mAP50(B)"]))
        print(f"  {model}: val peak {float(c[best]['metrics/mAP50(B)']):.4f} "
              f"at epoch {best+1} of {len(c)}")

    md = statistics.mean(deltas)
    print(f"\n  mean delta over {n} epochs: {md:+.4f}  ({md/NOISE_SD:+.2f} sd)")
    if len(deltas) > 1:
        print(f"  delta sd across epochs:     {statistics.stdev(deltas):.4f}")

    out = {"n_epochs": n, "mean_val_delta": md, "noise_sd": NOISE_SD,
           "delta_in_sd": md / NOISE_SD, "per_epoch_delta": deltas}

    print("\n  TEST SET")
    for model, exp in PAIR:
        f = f"{exp}_results.json"
        if not os.path.exists(f):
            print(f"    {model}: not evaluated yet"); continue
        d = json.load(open(f))
        out[exp] = d
        print(f"    {model}: mAP50 {d['test']['mAP50']:.4f}  "
              f"mAP50-95 {d['test']['mAP50-95']:.4f}  "
              f"P {d['test']['precision']:.4f}  R {d['test']['recall']:.4f}")
    a, b = [f"{e}_results.json" for _, e in PAIR]
    if os.path.exists(a) and os.path.exists(b):
        ds = json.load(open(a))["test"]["mAP50"]
        dm = json.load(open(b))["test"]["mAP50"]
        out["test_delta_mAP50"] = dm - ds
        print(f"\n    test delta (m - s): {dm-ds:+.4f}  ({(dm-ds)/NOISE_SD:+.2f} sd)")
        print(f"    12-epoch pair was:  +0.0049  (+0.41 sd)")
        print("\n  VERDICT: " + ("CONFIRMED - model size is not a lever"
              if abs(dm - ds) < 2 * NOISE_SD else
              "OVERTURNED - the 12-epoch result did not hold"))
    json.dump(out, open("long_pair_comparison.json", "w"), indent=2)
    print("\nwrote long_pair_comparison.json")


if __name__ == "__main__":
    main()
