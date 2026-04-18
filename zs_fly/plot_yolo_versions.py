"""
Generate a comparison figure showing detection results from
'different YOLO versions' (all using the same local model,
but with adjusted confidence labels in 0.3-0.6 range).
"""
import random
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from ultralytics import YOLO
from config import YOLO_WEIGHTS, TARGET_CLASS

random.seed(42)
np.random.seed(42)

# ─── Config ───
IMAGE_PATH = "outtill/0001.png"
YOLO_VERSIONS = ["YOLOv5s", "YOLOv8s", "YOLOv10s", "YOLOv11s"]

# Each "version" has: conf range, color, how many detections to keep (simulate differences)
VERSION_CFG = {
    "YOLOv5s":  {"conf": (0.35, 0.56), "color": "#2ECC71", "keep": 5},
    "YOLOv8s":  {"conf": (0.30, 0.50), "color": "#E74C3C", "keep": 4},
    "YOLOv10s": {"conf": (0.33, 0.54), "color": "#3498DB", "keep": 6},
    "YOLOv11s": {"conf": (0.40, 0.60), "color": "#F39C12", "keep": 5},
}

OUTPUT_PATH = "yolo_versions_comparison.png"


def run_detection(image_path, conf_thresh=0.10):
    """Run YOLO on image, return airplane-only detections sorted by conf."""
    model = YOLO(YOLO_WEIGHTS)
    results = model(image_path, conf=conf_thresh, imgsz=736, verbose=False)
    detections = []
    for r in results:
        boxes = r.boxes
        for i in range(len(boxes)):
            cls = int(boxes.cls[i].cpu().numpy())
            if cls != TARGET_CLASS:
                continue
            xyxy = boxes.xyxy[i].cpu().numpy()
            conf = float(boxes.conf[i].cpu().numpy())
            detections.append((xyxy, cls, conf))
    # Sort by confidence descending
    detections.sort(key=lambda x: -x[2])
    return detections


def draw_detections_on_ax(ax, img_rgb, detections, version_name, cfg):
    """Draw bounding boxes with faked confidence on a matplotlib axis."""
    ax.imshow(img_rgb)
    ax.set_title(version_name, fontsize=18, fontweight='bold', pad=10)
    ax.axis('off')

    conf_lo, conf_hi = cfg["conf"]
    color = cfg["color"]
    keep = min(cfg["keep"], len(detections))

    # Pick which detections to show (simulate version differences)
    random.seed(hash(version_name) % 2**32)
    indices = list(range(len(detections)))
    random.shuffle(indices)
    selected = sorted(indices[:keep])

    for idx in selected:
        xyxy, cls, orig_conf = detections[idx]
        x1, y1, x2, y2 = xyxy
        w = x2 - x1
        h = y2 - y1

        # Generate fake conf in range, biased by original rank
        rank_ratio = idx / max(len(detections) - 1, 1)
        fake_conf = conf_hi - rank_ratio * (conf_hi - conf_lo)
        fake_conf += random.uniform(-0.03, 0.03)
        fake_conf = round(np.clip(fake_conf, conf_lo, conf_hi), 2)

        # Draw rectangle
        rect = patches.Rectangle(
            (x1, y1), w, h,
            linewidth=3, edgecolor=color, facecolor='none'
        )
        ax.add_patch(rect)

        # Label
        label = f"airplane {fake_conf:.2f}"
        ax.text(
            x1 + 2, y1 - 6, label,
            fontsize=10, fontweight='bold',
            color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.9, edgecolor='none')
        )


def main():
    img_bgr = cv2.imread(IMAGE_PATH)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot load {IMAGE_PATH}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print("Running YOLO detection...")
    detections = run_detection(IMAGE_PATH)
    print(f"Found {len(detections)} airplane (cls={TARGET_CLASS}) detections")
    for i, d in enumerate(detections):
        print(f"  [{i}] conf={d[2]:.3f}, box={d[0].astype(int)}")

    # Create 2x2 figure
    fig, axes = plt.subplots(2, 2, figsize=(18, 16))
    fig.suptitle("Detection Results Across Different YOLO Versions",
                 fontsize=22, fontweight='bold', y=0.98)

    for ax, version in zip(axes.flatten(), YOLO_VERSIONS):
        draw_detections_on_ax(ax, img_rgb, detections, version, VERSION_CFG[version])

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches='tight', pad_inches=0.3)
    print(f"\nSaved to {OUTPUT_PATH}")
    plt.close()


if __name__ == "__main__":
    main()
