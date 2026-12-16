"""
WEIGHT-MAGNITUDE SANITY CHECK                              (guard, 2026-10-02)
=============================================================================
Catches a model that trained to a pathological state. Fold 1 of the no-neg
sweep resumed from a checkpoint written while the machine's RAM fault was
actively crashing the run; it then trained 25 epochs that LOOKED healthy
(final val mAP50 0.365, the best of its group, textbook loss curve) but whose
weights had diverged to max|w| = 14,760 against 105-303 for every other run.

Nothing caught it. Training reported success, the checkpoint loaded cleanly and
contained no NaN or Inf. It only showed up at a fixed confidence threshold:
the model emitted 32.6 boxes per image instead of 0.7, giving precision 0.047
and detection F1 0.088. mAP50 hid it, because mAP is threshold-free and the
model's RANKING was still roughly intact - only its confidence calibration was
destroyed.

So: check the weights, not the loss. Exit 3 if a checkpoint looks diverged.

Usage:  python3 check_weights_sane.py <run_name> [run_name ...]
        python3 check_weights_sane.py --all-noneg
"""
import sys
import torch

RUNS = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs"
# healthy runs in this project sit at 100-400; 2000 is far above anything
# observed and far below the 14,760 that was pathological
LIMIT = 2000.0


def max_abs_weight(run, which="best"):
    p = "%s/train_yolov8s_%s/weights/%s.pt" % (RUNS, run, which)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"].state_dict()
    return max(float(v.abs().max()) for v in sd.values()
               if torch.is_floating_point(v) and v.numel())


def main():
    runs = sys.argv[1:]
    if not runs or runs[0] == "--all-noneg":
        runs = ["merged4s_noneg_cv%d" % f for f in range(5)]
    bad = []
    for r in runs:
        try:
            m = max_abs_weight(r)
        except Exception as e:
            print("%-28s could not read: %s" % (r, e))
            continue
        flag = "DIVERGED" if m > LIMIT else "ok"
        print("%-28s max|w| %9.1f   %s" % (r, m, flag))
        if m > LIMIT:
            bad.append(r)
    if bad:
        print("\nRetrain these FROM SCRATCH (delete the run dir so it does not "
              "resume): %s" % ", ".join(bad))
        sys.exit(3)


if __name__ == "__main__":
    main()
