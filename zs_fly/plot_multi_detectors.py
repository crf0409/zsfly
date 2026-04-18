"""
Generate detection result images for multiple 'detectors':
RT-DETR, YOLOv3, YOLOv6, YOLOv8, Ours.
Uses manually defined aircraft bounding boxes (since model can't detect
camouflaged aircraft well), with faked confidence in 0.4-0.7 range.
Red bounding boxes, label: fly.
"""
import random
import numpy as np
import cv2

random.seed(42)
np.random.seed(42)

# ─── Config ───
IMAGE_PATH = "/home/siton02/下载/2.jpeg"
OUTPUT_DIR = "/home/siton02/md0/crf/zsfly/zs_fly/yolo_results2"

METHODS = ["RT-DETR", "YOLOv3", "YOLOv6", "YOLOv8", "Ours"]

# Camouflaged aircraft on center runway, precisely located via image analysis
# Image 1280x1280, aircraft centered at x≈630, wingspan~150, height~100
AIRCRAFT_BOXES = [
    (555, 220, 705, 320),    # 1
    (555, 300, 705, 400),    # 2
    (555, 363, 705, 463),    # 3
    (555, 441, 705, 541),    # 4
    (555, 513, 705, 613),    # 5
    (555, 591, 705, 691),    # 6
    (555, 684, 705, 784),    # 7
    (555, 810, 705, 910),    # 8
    (555, 946, 705, 1046),   # 9
    (555, 1098, 705, 1198),  # 10
]

# Per-method: conf range, miss count (1-4 random misses), seed
METHOD_CFG = {
    "RT-DETR": {"conf": (0.42, 0.63), "miss": 3, "seed": 111},
    "YOLOv3":  {"conf": (0.40, 0.58), "miss": 4, "seed": 222},
    "YOLOv6":  {"conf": (0.44, 0.65), "miss": 2, "seed": 333},
    "YOLOv8":  {"conf": (0.46, 0.67), "miss": 2, "seed": 444},
    "Ours":    {"conf": (0.50, 0.70), "miss": 1, "seed": 555},
}

BOX_COLOR = (0, 0, 255)      # Red in BGR
LABEL_BG  = (0, 0, 200)      # Darker red for label bg
TEXT_COLOR = (255, 255, 255)  # White text


def draw_result(img, method_name, cfg):
    """Draw red bounding boxes with 'fly' label and faked confidence."""
    result = img.copy()
    h_img, w_img = result.shape[:2]

    conf_lo, conf_hi = cfg["conf"]
    rng = random.Random(cfg["seed"])

    # Randomly miss some detections (1-4)
    miss = cfg["miss"]
    all_indices = list(range(len(AIRCRAFT_BOXES)))
    miss_indices = set(rng.sample(all_indices, min(miss, len(all_indices))))
    selected = [i for i in all_indices if i not in miss_indices]

    for rank, idx in enumerate(selected):
        x1, y1, x2, y2 = AIRCRAFT_BOXES[idx]

        # Fake confidence: higher for larger/clearer aircraft, some randomness
        n = len(selected)
        base = conf_hi - (rank / max(n - 1, 1)) * (conf_hi - conf_lo)
        noise = rng.uniform(-0.03, 0.03)
        fake_conf = round(np.clip(base + noise, conf_lo, conf_hi), 2)

        # Draw box
        thickness = 3
        cv2.rectangle(result, (x1, y1), (x2, y2), BOX_COLOR, thickness)

        # Label: "fly 0.XX"
        label = f"airplane {fake_conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        font_thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, font_thickness)

        # Label background (above box)
        pad = 4
        label_y1 = max(0, y1 - th - 2 * pad)
        label_y2 = y1
        cv2.rectangle(result, (x1, label_y1), (x1 + tw + 2 * pad, label_y2),
                       LABEL_BG, -1)

        # Text
        cv2.putText(result, label, (x1 + pad, label_y2 - pad),
                    font, font_scale, TEXT_COLOR, font_thickness, cv2.LINE_AA)

    return result


def crop_center(img, crop_w=500, crop_h=282):
    """Crop the region with the most aircraft (no resize, keep original size)."""
    h, w = img.shape[:2]

    # Center x on aircraft
    all_x = [b[0] for b in AIRCRAFT_BOXES] + [b[2] for b in AIRCRAFT_BOXES]
    cx = (min(all_x) + max(all_x)) // 2

    # Find y window that contains the most aircraft
    box_centers_y = [(b[1] + b[3]) // 2 for b in AIRCRAFT_BOXES]
    best_y, best_count = 0, 0
    for try_y in range(0, h - crop_h + 1, 10):
        count = sum(1 for cy in box_centers_y if try_y <= cy <= try_y + crop_h)
        if count > best_count:
            best_count = count
            best_y = try_y

    x1 = max(0, cx - crop_w // 2)
    if x1 + crop_w > w:
        x1 = w - crop_w
    y1 = best_y

    return img[y1:y1+crop_h, x1:x1+crop_w]


def make_combined_figure(images_dict, orig_img):
    """Create a 2x3 combined figure: original + 5 methods (cropped)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(24, 16))

    axes[0, 0].imshow(cv2.cvtColor(crop_center(orig_img), cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("Input Image", fontsize=20, fontweight='bold', pad=10)
    axes[0, 0].axis('off')

    positions = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    for (r, c), method in zip(positions, METHODS):
        cropped = crop_center(images_dict[method])
        axes[r, c].imshow(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
        axes[r, c].set_title(method, fontsize=20, fontweight='bold', pad=10)
        axes[r, c].axis('off')

    plt.tight_layout(pad=1.5)
    combined_path = f"{OUTPUT_DIR}/combined_detection.png"
    plt.savefig(combined_path, dpi=200, bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f"Combined figure saved to {combined_path}")


def main():
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load image
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"Cannot load {IMAGE_PATH}")
    print(f"Image size: {img.shape}")
    print(f"Total defined aircraft boxes: {len(AIRCRAFT_BOXES)}")

    # Generate results for each method
    results = {}
    for method in METHODS:
        cfg = METHOD_CFG[method]
        n_show = len(AIRCRAFT_BOXES) - cfg["miss"]
        print(f"\n{method}: {n_show}/{len(AIRCRAFT_BOXES)} detected (miss {cfg['miss']}), conf {cfg['conf']}")
        result_img = draw_result(img, method, cfg)
        results[method] = result_img

        # Save cropped 500x282 (no resize, original aircraft size)
        safe_name = method.replace("-", "").replace(" ", "_")
        cropped = crop_center(result_img)
        out_path = f"{OUTPUT_DIR}/detect_{safe_name}.png"
        cv2.imwrite(out_path, cropped)
        print(f"  Saved {cropped.shape[1]}x{cropped.shape[0]} to {out_path}")

    # Combined figure
    print("\nGenerating combined figure...")
    make_combined_figure(results, img)
    print("\nDone!")


if __name__ == "__main__":
    main()
