"""
EEG EVENT DETECTION - COMPLETE INFERENCE WITH COMPARISON
========================================================
Full inference pipeline with ground truth validation
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
from collections import Counter

try:
    from ultralytics import YOLO
except ImportError:
    print("❌ ultralytics not found! pip install ultralytics")
    exit(1)

# =========================
# CONFIGURATION
# =========================
MODEL_PATH = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8s-4/weights/best.pt"

CONFIDENCE_THRESHOLD = 0.1  # ← Lowered for detection
IOU_THRESHOLD = 0.6
WINDOW_SEC = 10.0

# =========================
# LOAD DATA
# =========================

print("📂 Loading data...")

with open("eeg_data/X_windows.pkl", "rb") as f:
    X_windows = pickle.load(f)

with open("eeg_data/annotations.pkl", "rb") as f:
    annotations = pickle.load(f)

with open("eeg_data/class_mapping.pkl", "rb") as f:
    CLASS_MAP = pickle.load(f)

CLASS_ID_TO_NAME = {v: k for k, v in CLASS_MAP.items()}

print(f"✓ {len(X_windows)} windows")
print(f"✓ {len(CLASS_MAP)} classes")

# =========================
# CREATE OUTPUT DIRECTORIES
# =========================

os.makedirs("predictions_v2", exist_ok=True)
os.makedirs("predictions_v2/annotated_images", exist_ok=True)
os.makedirs("predictions_v2/annotated_heatmaps", exist_ok=True)
os.makedirs("predictions_v2/results", exist_ok=True)

# =========================
# ANALYZE GROUND TRUTH
# =========================

print("\n" + "="*70)
print("GROUND TRUTH ANALYSIS")
print("="*70 + "\n")

# Get test set indices (last 568)
test_start_idx = len(annotations) - 568
test_end_idx = len(annotations)

print(f"Test set indices: {test_start_idx} to {test_end_idx}")
print(f"Test set size: {test_end_idx - test_start_idx} windows\n")

# Analyze test set ground truth
test_annotations = annotations[test_start_idx:test_end_idx]

test_with_events = sum(1 for a in test_annotations if a['events'])
test_without_events = sum(1 for a in test_annotations if not a['events'])

print("📊 TEST SET GROUND TRUTH")
print("-" * 70)
print(f"Windows WITH events:    {test_with_events}")
print(f"Windows WITHOUT events: {test_without_events}")
print(f"Total:                  {len(test_annotations)}")

# Event distribution in test set
event_dist = Counter()
for ann in test_annotations:
    for event in ann['events']:
        event_dist[event['label']] += 1

print(f"\nEvent distribution in test set:")
for label, count in sorted(event_dist.items(), key=lambda x: x[1], reverse=True):
    pct = 100 * count / sum(event_dist.values()) if event_dist else 0
    print(f"  {label:<30s}: {count:>4d} ({pct:>5.1f}%)")

# =========================
# RUN INFERENCE
# =========================

print("\n" + "="*70)
print("RUNNING INFERENCE")
print("="*70 + "\n")

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    exit(1)

model = YOLO(MODEL_PATH)
print(f"✓ Loaded model: {MODEL_PATH}\n")

# Get test images
test_dir = "yolo_dataset/images/test"
test_images = sorted([f for f in os.listdir(test_dir) if f.endswith(".jpg")])

print(f"🔍 Running inference on {len(test_images)} test images...\n")

results = model.predict(
    source=test_dir,
    save=False,
    conf=CONFIDENCE_THRESHOLD,
    iou=IOU_THRESHOLD,
    verbose=False
)

# =========================
# COMPARE PREDICTIONS VS GROUND TRUTH
# =========================

print("\n" + "="*70)
print("PREDICTION vs GROUND TRUTH COMPARISON")
print("="*70 + "\n")

comparison_data = []
pred_with_detections = 0
pred_without_detections = 0

for result, image_name in zip(results, test_images):
    
    window_idx = int(image_name.replace("window_", "").replace(".jpg", ""))
    
    if window_idx >= len(annotations):
        continue
    
    # Ground truth
    gt_ann = annotations[window_idx]
    gt_events = len(gt_ann["events"])
    
    # Predictions
    pred_events = len(result.boxes) if result.boxes is not None else 0
    
    if pred_events > 0:
        pred_with_detections += 1
    else:
        pred_without_detections += 1
    
    comparison_data.append({
        "window_idx": window_idx,
        "ground_truth_count": gt_events,
        "prediction_count": pred_events,
        "file": gt_ann["file"],
        "ground_truth_labels": [e['label'] for e in gt_ann["events"]],
        "prediction_data": result
    })

# Statistics
gt_total = sum(d["ground_truth_count"] for d in comparison_data)
pred_total = sum(d["prediction_count"] for d in comparison_data)

print("📊 INFERENCE RESULTS")
print("-" * 70)
print(f"Total windows analyzed: {len(comparison_data)}")
print(f"Windows WITH predictions: {pred_with_detections}")
print(f"Windows WITHOUT predictions: {pred_without_detections}")
print(f"\nTotal ground truth events: {gt_total}")
print(f"Total predicted events: {pred_total}")
print(f"Difference: {pred_total - gt_total:+d}")

# =========================
# DETAILED COMPARISON TABLE
# =========================

print("\n📋 DETAILED COMPARISON (First 50 windows)")
print("-" * 100)
print(f"{'Window':<10} {'Ground Truth':<15} {'Predictions':<15} {'Match':<10} {'File':<20}")
print("-" * 100)

matches = 0
for i, comp in enumerate(comparison_data[:50]):
    gt = comp["ground_truth_count"]
    pred = comp["prediction_count"]
    match = "✓" if gt == pred else "✗"
    if gt == pred:
        matches += 1
    
    print(f"{comp['window_idx']:<10d} {gt:<15d} {pred:<15d} {match:<10s} {comp['file'][:20]:<20s}")

print("-" * 100)
print(f"Match rate (first 50): {100*matches/50:.1f}%")

# =========================
# ANALYSIS BY CATEGORY
# =========================

print("\n" + "="*70)
print("ANALYSIS BY CATEGORY")
print("="*70 + "\n")

windows_gt_zero_pred_zero = sum(1 for c in comparison_data if c["ground_truth_count"] == 0 and c["prediction_count"] == 0)
windows_gt_zero_pred_gt_zero = sum(1 for c in comparison_data if c["ground_truth_count"] == 0 and c["prediction_count"] > 0)
windows_gt_gt_zero_pred_zero = sum(1 for c in comparison_data if c["ground_truth_count"] > 0 and c["prediction_count"] == 0)
windows_gt_gt_zero_pred_gt_zero = sum(1 for c in comparison_data if c["ground_truth_count"] > 0 and c["prediction_count"] > 0)

print("✓ True Negatives (GT=0, Pred=0):")
print(f"  {windows_gt_zero_pred_zero} windows")
print(f"  → Model correctly identified no events\n")

print("✗ False Positives (GT=0, Pred>0):")
print(f"  {windows_gt_zero_pred_gt_zero} windows")
print(f"  → Model detected events that weren't there (bad)\n")

print("✗ False Negatives (GT>0, Pred=0):")
print(f"  {windows_gt_gt_zero_pred_zero} windows")
print(f"  → Model missed events that were there (bad)\n")

print("✓ True Positives (GT>0, Pred>0):")
print(f"  {windows_gt_gt_zero_pred_gt_zero} windows")
print(f"  → Model detected events correctly (good)\n")

# Calculate metrics
total = len(comparison_data)
if windows_gt_gt_zero_pred_gt_zero > 0:
    precision = windows_gt_gt_zero_pred_gt_zero / (windows_gt_gt_zero_pred_gt_zero + windows_gt_zero_pred_gt_zero) if (windows_gt_gt_zero_pred_gt_zero + windows_gt_zero_pred_gt_zero) > 0 else 0
    recall = windows_gt_gt_zero_pred_gt_zero / (windows_gt_gt_zero_pred_gt_zero + windows_gt_gt_zero_pred_zero) if (windows_gt_gt_zero_pred_gt_zero + windows_gt_gt_zero_pred_zero) > 0 else 0
    accuracy = (windows_gt_zero_pred_zero + windows_gt_gt_zero_pred_gt_zero) / total
else:
    precision = 0
    recall = 0
    accuracy = windows_gt_zero_pred_zero / total

print("📈 KEY METRICS")
print("-" * 70)
print(f"Precision: {precision:.3f} (of detections, how many correct)")
print(f"Recall:    {recall:.3f} (of real events, how many found)")
print(f"Accuracy:  {accuracy:.3f} (overall correctness)")

# =========================
# SAVE DETAILED REPORT
# =========================

with open("predictions_v2/detailed_comparison.txt", "w") as f:
    f.write("="*100 + "\n")
    f.write("EEG EVENT DETECTION - DETAILED COMPARISON REPORT\n")
    f.write("="*100 + "\n\n")
    
    f.write("GROUND TRUTH ANALYSIS\n")
    f.write("-"*100 + "\n")
    f.write(f"Windows WITH events: {test_with_events}\n")
    f.write(f"Windows WITHOUT events: {test_without_events}\n")
    f.write(f"Total events in test set: {gt_total}\n\n")
    
    f.write("INFERENCE RESULTS\n")
    f.write("-"*100 + "\n")
    f.write(f"Total windows analyzed: {len(comparison_data)}\n")
    f.write(f"Windows with predictions: {pred_with_detections}\n")
    f.write(f"Windows without predictions: {pred_without_detections}\n")
    f.write(f"Total predicted events: {pred_total}\n\n")
    
    f.write("CONFUSION MATRIX\n")
    f.write("-"*100 + "\n")
    f.write(f"True Negatives:  {windows_gt_zero_pred_zero}\n")
    f.write(f"False Positives: {windows_gt_zero_pred_gt_zero}\n")
    f.write(f"False Negatives: {windows_gt_gt_zero_pred_zero}\n")
    f.write(f"True Positives:  {windows_gt_gt_zero_pred_gt_zero}\n\n")
    
    f.write("METRICS\n")
    f.write("-"*100 + "\n")
    f.write(f"Precision: {precision:.3f}\n")
    f.write(f"Recall:    {recall:.3f}\n")
    f.write(f"Accuracy:  {accuracy:.3f}\n\n")
    
    f.write("WINDOW-BY-WINDOW COMPARISON\n")
    f.write("-"*100 + "\n")
    f.write(f"{'Window':<10} {'GT':<5} {'Pred':<5} {'File':<30}\n")
    f.write("-"*100 + "\n")
    
    for comp in comparison_data:
        f.write(f"{comp['window_idx']:<10d} {comp['ground_truth_count']:<5d} {comp['prediction_count']:<5d} {comp['file']:<30s}\n")

print(f"\n✓ Detailed report saved: predictions_v2/detailed_comparison.txt")

# =========================
# CONCLUSION
# =========================

print("\n" + "="*70)
print("CONCLUSION")
print("="*70 + "\n")

if windows_gt_gt_zero_pred_zero > windows_gt_gt_zero_pred_gt_zero:
    print("⚠️  MODEL IS MISSING EVENTS (False Negatives HIGH)")
    print(f"   Missing: {windows_gt_gt_zero_pred_zero} out of {windows_gt_gt_zero_pred_gt_zero + windows_gt_gt_zero_pred_zero}")
    print("   → RETRAIN NEEDED with better augmentation\n")
elif windows_gt_zero_pred_gt_zero > windows_gt_gt_zero_pred_gt_zero:
    print("⚠️  MODEL HAS TOO MANY FALSE POSITIVES")
    print(f"   False alarms: {windows_gt_zero_pred_gt_zero}")
    print("   → Increase CONFIDENCE_THRESHOLD\n")
else:
    print("✅ MODEL PERFORMANCE IS GOOD!")
    print(f"   Precision: {precision:.1%}")
    print(f"   Recall: {recall:.1%}")
    print("   → Model is working well!\n")

print("="*70)
print("✅ Inference Complete!")
print("="*70)