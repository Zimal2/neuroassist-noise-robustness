"""
EEG EVENT DETECTION PIPELINE - PART 2: VISUALIZATION & YOLO LABELS
==================================================================
This script:
- Generates EEG waveform images (similar to standard EEG printouts)
- Creates YOLO-formatted bounding box labels
- Generates heatmap visualizations
- Creates debugging visualizations with annotations overlaid

Output format: YOLO detection (bounding boxes on EEG signals)
- x_center, y_center, width, height in normalized coordinates
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from tqdm import tqdm
from pathlib import Path

# =========================
# LOAD DATA FROM PART 1
# =========================

print("📂 Loading data from Part 1...")

with open("eeg_data/X_windows.pkl", "rb") as f:
    X_windows = pickle.load(f)

with open("eeg_data/annotations.pkl", "rb") as f:
    annotations = pickle.load(f)

with open("eeg_data/class_mapping.pkl", "rb") as f:
    CLASS_MAP = pickle.load(f)

print(f"✓ Loaded {len(X_windows)} windows")
print(f"✓ Loaded {len(annotations)} annotations")

# =========================
# CREATE OUTPUT DIRECTORIES
# =========================

os.makedirs("eeg_images", exist_ok=True)
os.makedirs("eeg_heatmaps", exist_ok=True)
os.makedirs("yolo_labels", exist_ok=True)
os.makedirs("debug_visualizations", exist_ok=True)

# =========================
# VISUALIZATION SETTINGS
# =========================

CHANNEL_SPACING = 270      # vertical distance between channels (adjust for clarity)
AMPLITUDE_SCALE = 150      # scale for waveform amplitude
WINDOW_SIZE = (16, 12)     # figure size in inches
DPI = 150

# Color mapping for event classes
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
# PART 2A: GENERATE EEG WAVEFORM IMAGES
# =========================

def generate_eeg_waveform_images():
    """Generate standard EEG waveform images (like clinical printouts)"""
    
    print("\n🎨 Generating EEG waveform images...")
    
    for i in tqdm(range(len(X_windows))):
        
        window = X_windows[i]
        
        plt.figure(figsize=WINDOW_SIZE, dpi=DPI)
        
        offset = 0
        
        # Plot each channel
        for ch in range(window.shape[0]):
            
            signal = window[ch]
            
            # Remove DC offset
            signal = signal - np.mean(signal)
            
            # Scale amplitude
            signal = signal * AMPLITUDE_SCALE / np.std(signal) if np.std(signal) > 0 else signal * AMPLITUDE_SCALE
            
            # Plot
            plt.plot(
                signal + offset,
                linewidth=0.8,
                color="black"
            )
            
            offset += CHANNEL_SPACING
        
        # Remove axes
        plt.xlim(0, window.shape[1])
        plt.ylim(-CHANNEL_SPACING, offset)
        plt.yticks([])
        plt.xticks([])
        plt.box(False)
        plt.tight_layout(pad=0)
        
        # Save
        plt.savefig(
            f"eeg_images/window_{i:06d}.jpg",
            bbox_inches="tight",
            pad_inches=0,
            dpi=DPI
        )
        
        plt.close()
    
    print(f"✓ Generated {len(X_windows)} waveform images in eeg_images/")


# =========================
# PART 2B: GENERATE YOLO LABELS
# =========================

def generate_yolo_labels():
    """Generate YOLO-format bounding box labels"""
    
    print("\n📦 Generating YOLO labels...")
    
    WINDOW_SEC = 10.0
    
    for i, ann in tqdm(enumerate(annotations)):
        
        label_file = f"yolo_labels/window_{i:06d}.txt"
        
        lines = []
        
        for event in ann["events"]:
            
            label = event["label"]
            
            # Convert from absolute time to window-relative time
            start_t = event["event_start"] - ann["window_start"]
            end_t = event["event_end"] - ann["window_start"]
            
            # Clip to window boundaries
            start_t = max(0, start_t)
            end_t = min(WINDOW_SEC, end_t)
            
            # Skip if entirely outside window
            if end_t <= start_t:
                continue
            
            # Get class ID
            class_id = CLASS_MAP.get(label, len(CLASS_MAP))
            
            # YOLO format: x_center, y_center, width, height (all normalized 0-1)
            x_center = ((start_t + end_t) / 2) / WINDOW_SEC
            width = (end_t - start_t) / WINDOW_SEC
            
            # Full height for EEG (spans all channels)
            y_center = 0.5
            height = 1.0
            
            line = f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
            lines.append(line)
        
        # Write label file
        with open(label_file, "w") as f:
            for line in lines:
                f.write(line + "\n")
    
    print(f"✓ Generated {len(annotations)} YOLO label files in yolo_labels/")


# =========================
# PART 2C: GENERATE HEATMAPS
# =========================

def generate_heatmaps():
    """Generate channel-time heatmaps"""
    
    print("\n🔥 Generating heatmaps...")
    
    for i, window in tqdm(enumerate(X_windows)):
        
        # Normalize each channel independently
        normalized_window = np.zeros_like(window, dtype=float)
        
        for ch in range(window.shape[0]):
            channel_data = window[ch]
            mean = np.mean(channel_data)
            std = np.std(channel_data)
            
            if std > 0:
                normalized_window[ch] = (channel_data - mean) / std
            else:
                normalized_window[ch] = channel_data
        
        plt.figure(figsize=(14, 8), dpi=DPI)
        
        im = plt.imshow(
            normalized_window,
            aspect="auto",
            origin="lower",
            cmap="RdBu_r",
            interpolation="bilinear"
        )
        
        plt.colorbar(im, label="Normalized Amplitude (σ)")
        plt.xlabel("Time Samples")
        plt.ylabel("Channel")
        plt.title(f"Window {i:06d} - EEG Heatmap")
        plt.tight_layout()
        
        plt.savefig(
            f"eeg_heatmaps/window_{i:06d}.png",
            dpi=DPI
        )
        
        plt.close()
    
    print(f"✓ Generated {len(X_windows)} heatmaps in eeg_heatmaps/")


# =========================
# PART 2D: DEBUG VISUALIZATIONS (WITH BOXES)
# =========================

def generate_debug_visualizations(max_visualizations=50):
    """Generate labeled visualizations for debugging (with bounding boxes drawn)"""
    
    print(f"\n🐛 Generating {min(max_visualizations, len(X_windows))} debug visualizations...")
    
    for i in tqdm(range(min(max_visualizations, len(X_windows)))):
        
        window = X_windows[i]
        ann = annotations[i]
        
        # Create figure with waveform
        fig, ax = plt.subplots(figsize=WINDOW_SIZE, dpi=DPI)
        
        offset = 0
        
        # Plot channels
        for ch in range(window.shape[0]):
            signal = window[ch]
            signal = signal - np.mean(signal)
            signal = signal * AMPLITUDE_SCALE / np.std(signal) if np.std(signal) > 0 else signal * AMPLITUDE_SCALE
            
            ax.plot(signal + offset, linewidth=0.8, color="black")
            offset += CHANNEL_SPACING
        
        # Draw event boxes
        for event in ann["events"]:
            
            start = event["event_start"] - ann["window_start"]
            end = event["event_end"] - ann["window_start"]
            
            # Clip to window
            start = max(0, start)
            end = min(10, end)
            
            if end <= start:
                continue
            
            # Convert time to sample indices (0-10 seconds to pixel coordinates)
            width = end - start
            x_start = start * (window.shape[1] / 10)
            x_width = width * (window.shape[1] / 10)
            
            label = event["label"]
            color = COLOR_MAP.get(label, "#FF0000")
            
            # Draw rectangle
            rect = Rectangle(
                (x_start, -CHANNEL_SPACING),
                x_width,
                offset + 2*CHANNEL_SPACING,
                fill=False,
                edgecolor=color,
                linewidth=2.5,
                alpha=0.8
            )
            ax.add_patch(rect)
            
            # Add label text
            ax.text(
                x_start,
                offset + CHANNEL_SPACING/2,
                f"  {label}",
                fontsize=9,
                color=color,
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7)
            )
        
        ax.set_xlim(0, window.shape[1])
        ax.set_ylim(-CHANNEL_SPACING, offset)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        
        # Title with metadata
        title = f"Window {i:06d} | {ann['file']} | "
        title += f"{len(ann['events'])} event(s)"
        ax.set_title(title, fontsize=12, weight="bold", pad=10)
        
        plt.tight_layout()
        
        plt.savefig(
            f"debug_visualizations/window_{i:06d}_labeled.png",
            dpi=DPI,
            bbox_inches="tight"
        )
        
        plt.close()
    
    print(f"✓ Generated debug visualizations in debug_visualizations/")


# =========================
# PART 2E: STATISTICS REPORT
# =========================

def generate_statistics_report():
    """Generate summary statistics"""
    
    print("\n📊 Generating statistics report...")
    
    report = []
    report.append("="*70)
    report.append("EEG EVENT DETECTION - PART 2 SUMMARY")
    report.append("="*70)
    report.append("")
    
    # Count events
    event_counts = {}
    for ann in annotations:
        for event in ann["events"]:
            label = event["label"]
            event_counts[label] = event_counts.get(label, 0) + 1
    
    report.append("EVENT DISTRIBUTION")
    report.append("-" * 70)
    report.append(f"{'Class':<30} {'Count':>10} {'%':>10}")
    report.append("-" * 70)
    
    total_events = sum(event_counts.values())
    
    for label, count in sorted(event_counts.items(), key=lambda x: x[1], reverse=True):
        pct = 100 * count / total_events if total_events > 0 else 0
        report.append(f"{label:<30} {count:>10d} {pct:>9.1f}%")
    
    report.append("-" * 70)
    report.append(f"{'TOTAL':<30} {total_events:>10d} {100.0:>9.1f}%")
    report.append("")
    
    # Output stats
    report.append("OUTPUT FILES GENERATED")
    report.append("-" * 70)
    
    eeg_img_count = len([f for f in os.listdir("eeg_images") if f.endswith(".png")])
    heatmap_count = len([f for f in os.listdir("eeg_heatmaps") if f.endswith(".png")])
    label_count = len([f for f in os.listdir("yolo_labels") if f.endswith(".txt")])
    debug_count = len([f for f in os.listdir("debug_visualizations") if f.endswith(".png")])
    
    report.append(f"EEG waveform images:     {eeg_img_count:>6d}")
    report.append(f"Heatmap images:          {heatmap_count:>6d}")
    report.append(f"YOLO label files:        {label_count:>6d}")
    report.append(f"Debug visualizations:    {debug_count:>6d}")
    report.append("")
    report.append("="*70)
    
    # Print and save
    text = "\n".join(report)
    print(text)
    
    with open("eeg_data/part2_report.txt", "w") as f:
        f.write(text)
    
    print("\n✓ Report saved to eeg_data/part2_report.txt")


# =========================
# MAIN
# =========================

def main():
    
    print("\n" + "="*70)
    print("EEG EVENT DETECTION PIPELINE - PART 2")
    print("="*70)
    
    # Generate all visualizations
    generate_eeg_waveform_images()
    generate_heatmaps()
    generate_debug_visualizations(max_visualizations=100)
    
    # Generate YOLO labels
    generate_yolo_labels()
    
    # Statistics
    generate_statistics_report()
    
    print("\n✅ Pipeline Part 2 Complete!\n")


if __name__ == "__main__":
    main()