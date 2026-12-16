"""Evaluate last.pt (epoch 25) for both long-pair models.

Why this exists: best.pt is the argmax of a 25-point noisy val curve, which is an
upward-BIASED estimator of a model's quality - and yolov8s got a lone 0.3550
spike at epoch 4 while yolov8m's curve never spiked. A best.pt comparison can
therefore favour yolov8s through selection luck alone. last.pt is both models at
epoch 25 exactly, so it involves no selection at all: both are overfit, but
equally so, at the same point of the same schedule. Reported alongside best.pt,
not instead of it.
"""
import json, sys
from pathlib import Path

sys.argv = ["trainYolo.py", "merged4s_long_s_cv4"]
RUNS = Path("/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs")
PAIR = [("yolov8s", "merged4s_long_s_cv4"), ("yolov8m", "merged4s_long_m_cv4")]
DATA = "yolo_dataset_merged4s_clean_fold4/data.yaml"

from ultralytics import YOLO
import torch

out = {}
for model_name, exp in PAIR:
    w = RUNS / f"train_{model_name}_{exp}" / "weights" / "last.pt"
    try:
        ep = torch.load(w, map_location="cpu", weights_only=False).get("epoch")
    except Exception as e:
        print(f"{model_name}: last.pt unreadable ({e})"); continue
    m = YOLO(str(w))
    r = m.val(data=DATA, imgsz=640, batch=16, device=0, iou=0.6,
              split="test", verbose=False)
    out[model_name] = {"checkpoint_epoch_0indexed": ep,
                       "mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
                       "precision": float(r.box.mp), "recall": float(r.box.mr)}
    print(f"{model_name} last.pt (epoch {ep}): test mAP50 {r.box.map50:.4f}  "
          f"mAP50-95 {r.box.map:.4f}", flush=True)

if len(out) == 2:
    d = out["yolov8m"]["mAP50"] - out["yolov8s"]["mAP50"]
    out["delta_mAP50_m_minus_s"] = d
    out["delta_in_sd"] = d / 0.012
    print(f"\nlast.pt delta (m - s): {d:+.4f}  ({d/0.012:+.2f} sd) "
          f"- selection-free, both at epoch 25")
json.dump(out, open("long_pair_last_checkpoint.json", "w"), indent=2)
print("wrote long_pair_last_checkpoint.json")
