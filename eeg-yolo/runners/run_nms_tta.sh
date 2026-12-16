#!/usr/bin/env bash
# Runs the NMS-IoU sweep and the TTA test, then writes the outcome into
# PROJECT_NOTES.md. Self-contained - no further input needed.
#
# Both knobs can move mAP (unlike the confidence threshold, which averages out).
# TTA is a genuine test, not an expected win: Ultralytics' TTA flips images
# horizontally, which reverses time. A negative result is still worth recording.
#
# Usage:  setsid nohup ./run_nms_tta.sh > run_nms_tta_stdout.log 2>&1 &

cd "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/EEG WORK" || exit 1
export PYTHONPATH="$PWD"
export QT_QPA_PLATFORM=offscreen
export MPLBACKEND=Agg

LOG=nms_tta_master.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "=================================================="
say "NMS IoU SWEEP + TTA TEST  (fold 4 test split)"
say "free disk: $(df -h . | awk 'NR==2{print $4}')"
say "=================================================="

python3 -u nms_tta_test.py > nms_tta_run.log 2>&1
rc=$?
say "run exit=$rc"
tail -20 nms_tta_run.log | tee -a "$LOG"

say "writing results into PROJECT_NOTES.md"
python3 -u - <<'PY' >> "$LOG" 2>&1
import json, os, datetime

if not os.path.exists('nms_tta_results.json'):
    print("no results file - nothing written")
    raise SystemExit(0)

res = json.load(open('nms_tta_results.json'))
plain = [x for x in res if not x['augment']]
tta = [x for x in res if x['augment']]
if not plain:
    print("no plain results - nothing written")
    raise SystemExit(0)

base = next((x for x in plain if abs(x['iou'] - 0.60) < 1e-9), plain[0])
best = max(plain, key=lambda x: x['mAP50'])
gain = best['mAP50'] - base['mAP50']

L = ["\n### NMS IoU sweep + TTA (fold 4 test, %s)\n"
     % datetime.date.today().isoformat(),
     "Both knobs change the *set* of detections, so unlike the confidence",
     "threshold they can move mAP.\n",
     "| setting | mAP50 | mAP50-95 | P | R |",
     "|---|---|---|---|---|"]
for x in plain:
    tag = "iou %.2f%s" % (x['iou'], " *(default)*" if x is base else "")
    L.append("| %s | %.4f | %.4f | %.3f | %.3f |"
             % (tag, x['mAP50'], x['mAP50_95'], x['P'], x['R']))
for x in tta:
    L.append("| iou %.2f **+ TTA** | %.4f | %.4f | %.3f | %.3f |"
             % (x['iou'], x['mAP50'], x['mAP50_95'], x['P'], x['R']))

L.append("")
if gain > 0.005:
    L += ["**NMS IoU matters.** Best is **%.2f** (mAP50 %.4f vs %.4f at the 0.60"
          % (best['iou'], best['mAP50'], base['mAP50']),
          "default) — **%+.4f for free**, no retraining and no cost at deployment." % gain,
          "Apply `iou=%.2f` at inference everywhere, and re-run the confidence" % best['iou'],
          "sweep on top of it since the two interact."]
else:
    L += ["**NMS IoU does not matter here.** Best %.2f gives %+.4f over the 0.60"
          % (best['iou'], gain),
          "default — within noise. The 0.60 default was already fine; the",
          "under-segmentation seen by eye is not caused by NMS. **Do not revisit.**"]

if tta:
    t = tta[0]
    same = next((x for x in plain if abs(x['iou'] - t['iou']) < 1e-9), best)
    d = t['mAP50'] - same['mAP50']
    L.append("")
    if d > 0.005:
        L += ["**TTA helps** (%+.4f mAP50) despite the time-reversing flip." % d,
              "Costs 2-3x inference time — worth it only if throughput is not a",
              "constraint."]
    elif d < -0.005:
        L += ["**TTA HURTS** (%+.4f mAP50) — as suspected. Ultralytics' TTA flips" % d,
              "images horizontally, which reverses time; the model was trained with",
              "`fliplr=0` because time direction is meaningful. The flipped pass is",
              "out-of-distribution and poisons the merge. **Do not use TTA on this",
              "task.** Move it to the CANNOT WORK list."]
    else:
        L += ["**TTA is neutral** (%+.4f mAP50) and costs 2-3x inference time." % d,
              "The scale passes and the harmful time-reversing flip appear to cancel.",
              "Not worth adopting."]
L.append("")

notes = open('PROJECT_NOTES.md').read()
block = "\n".join(L)
anchor = "\n## 13. Key file map"
notes = notes.replace(anchor, block + anchor, 1) if anchor in notes else notes + block
open('PROJECT_NOTES.md', 'w').write(notes)
print("PROJECT_NOTES.md updated")
print(block)
PY

say "=================================================="
say "DONE   read PROJECT_NOTES.md and $LOG"
say "=================================================="
