"""
Validate the optimised texture through the *original* Blender + YOLO pipeline.

This script must be run inside Blender's Python environment because
xuan_jian.py uses bpy.

Usage (standalone):
    blender --background --python validate.py -- [texture_path]

Or import from another script running inside Blender.
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from config import RESULT_DIR


def validate(texture_path=None):
    """Run the original Blender + YOLO evaluation and return mAP."""
    if texture_path is None:
        for name in ("best_texture.png", "final_texture.png"):
            p = os.path.join(RESULT_DIR, name)
            if os.path.exists(p):
                texture_path = p
                break

    if texture_path is None or not os.path.exists(texture_path):
        print("Error: no texture found. Run optimize_texture.py first.")
        return None

    print(f"Validating: {texture_path}")
    print("Running original Blender + YOLO pipeline …")

    from xuan_jian import get_texture_evaluation_score

    score = get_texture_evaluation_score(texture_path)

    print(f"\n{'=' * 50}")
    print(f"  mAP@0.5:0.95 = {score:.4f}")
    print(f"{'=' * 50}")

    if score < 0.05:
        print("Excellent — near-zero detection.")
    elif score < 0.15:
        print("Good adversarial effect.")
    elif score < 0.30:
        print("Moderate — consider more optimisation steps.")
    else:
        print("Weak — texture needs further work.")

    return score


if __name__ == "__main__":
    # When invoked via `blender --background --python validate.py -- path`
    argv = sys.argv
    if "--" in argv:
        args = argv[argv.index("--") + 1:]
        path = args[0] if args else None
    else:
        path = argv[1] if len(argv) > 1 else None
    validate(path)
