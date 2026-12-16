"""
EEG EVENT DETECTION - INFERENCE WITH VISUALIZATIONS
===================================================
Runs inference and generates annotated EEG images with bounding boxes
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')              # ← ADD HERE
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tqdm import tqdm

try:
    from ultralytics import YOLO
except ImportError:
    print("❌ ultralytics not found! pip install ultralytics")
    exit(1)

# =========================
# CONFIGURATION
# =========================
MODEL_PATH = "/home/ahmadsarmadali/Documents/Zimal_eeg_work/eeg-yolo-main/eeg_yolo_runs/train_yolov8s-4/weights/best.pt"

CONFIDENCE_THRESHOLD = 0.1
IOU_THRESHOLD = 0.6
WINDOW_SEC = 10.0

# Visualization settings
CHANNEL_SPACING = 300      # Space between channels
AMPLITUDE_SCALE = 200      # Waveform amplitude
WINDOW_SIZE = (16, 12)     # Figure size
DPI = 150

# =========================
# CREATE OUTPUT DIRECTORIES
# =========================

os.makedirs("predictions", exist_ok=True)
os.makedirs("predictions/annotated_images", exist_ok=True)
os.makedirs("predictions/annotated_heatmaps", exist_ok=True)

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

# Color map
COLOR_MAP = {
    "Sharp Wave": "#FF0000",
    "Spike": "#FF6600",
    "Spike and Wave": "#FFAA00",
    "Sharp and Slow Wave": "#FF3333",
    "Low Voltage": "#0066FF",
    "Delta Slow Wave": "#00AA00",
    "Delta and Theta Wave": "#00CC00",
    "Theta Wave": "#00FF00",
    "Polyspike": "#FF00FF",
    "Burst Suppression": "#0088FF",
    "Triphasic Wave": "#FF0088",
    "Artifacts": "#888888",
    "Normal": "#CCCCCC",
    "Slow Wave": "#006600",
    "High Amplitude Slow": "#009900",
    "Spindle": "#FF9900",
    "K-Complex": "#99FF00",
    "Sleep Spindle": "#009999",
}

# =========================
# LOAD MODEL & RUN INFERENCE
# =========================

print("\n" + "="*70)
print("INFERENCE WITH VISUALIZATIONS")
print("="*70 + "\n")

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found: {MODEL_PATH}")
    exit(1)

model = YOLO(MODEL_PATH)
print(f"✓ Loaded model\n")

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
# GENERATE ANNOTATED IMAGES
# =========================

print("🎨 Generating annotated visualizations...\n")

for result, image_name in tqdm(zip(results, test_images), total=len(test_images)):
    
    window_idx = int(image_name.replace("window_", "").replace(".jpg", ""))
    
    if window_idx >= len(X_windows):
        continue
    
    window = X_windows[window_idx]
    ann = annotations[window_idx]
    
    # Create figure
    fig, ax = plt.subplots(figsize=WINDOW_SIZE, dpi=DPI)
    
    offset = 0
    
    # Plot channels
    for ch in range(window.shape[0]):
        signal = window[ch]
        signal = signal - np.mean(signal)
        
        if np.std(signal) > 0:
            signal = signal * AMPLITUDE_SCALE / np.std(signal)
        else:
            signal = signal * AMPLITUDE_SCALE
        
        ax.plot(signal + offset, linewidth=1.0, color="black")
        offset += CHANNEL_SPACING
    
    # Draw ground truth (green)
    for event in ann["events"]:
        start = event["event_start"] - ann["window_start"]
        end = event["event_end"] - ann["window_start"]
        
        start = max(0, start)
        end = min(WINDOW_SEC, end)
        
        if end <= start:
            continue
        
        width = end - start
        x_start = start * (window.shape[1] / WINDOW_SEC)
        x_width = width * (window.shape[1] / WINDOW_SEC)
        
        rect = Rectangle(
            (x_start, -CHANNEL_SPACING),
            x_width,
            offset + 2*CHANNEL_SPACING,
            fill=False,
            edgecolor="green",
            linewidth=2,
            linestyle="-",
            alpha=0.7
        )
        ax.add_patch(rect)
    
    # Draw predictions (red dashed)
    if result.boxes is not None and len(result.boxes) > 0:
        for box in result.boxes:
            x_center, y_center, width_norm, height_norm = box.xywhn[0].cpu().numpy()

            conf = box.conf[0].cpu().numpy()
            class_id = int(box.cls[0].cpu().numpy())
            
            start_t = (x_center - width_norm/2) * WINDOW_SEC
            end_t = (x_center + width_norm/2) * WINDOW_SEC
            
            x_start = start_t * (window.shape[1] / WINDOW_SEC)
            x_width = (end_t - start_t) * (window.shape[1] / WINDOW_SEC)
            
            class_name = CLASS_ID_TO_NAME.get(class_id, "Unknown")
            color = COLOR_MAP.get(class_name, "#FF0000")
            
            rect = Rectangle(
                (x_start, -CHANNEL_SPACING),
                x_width,
                offset + 2*CHANNEL_SPACING,
                fill=False,
                edgecolor=color,
                linewidth=2.5,
                linestyle="--",
                alpha=0.9
            )
            ax.add_patch(rect)
    
    # Formatting
    ax.set_xlim(0, window.shape[1])
    ax.set_ylim(-CHANNEL_SPACING, offset)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    n_gt = len(ann["events"])
    n_pred = len(result.boxes) if result.boxes is not None else 0
    title = f"Window {window_idx:06d} | GT: {n_gt}, Pred: {n_pred}"
    ax.set_title(title, fontsize=11, weight="bold", pad=10)
    
    plt.tight_layout()
    
    plt.savefig(
        f"predictions/annotated_images/window_{window_idx:06d}_annotated.jpg",
        dpi=DPI,
        bbox_inches="tight"
    )
    
    plt.close()

print(f"\n✓ Generated annotated images in predictions/annotated_images/")

print("\n" + "="*70)
print("✅ Inference Complete!")
print("="*70)
print("\nOpen: predictions/annotated_images/")
print("Legend: 🟢 Green=Ground Truth, 🔴 Red Dashed=Prediction")