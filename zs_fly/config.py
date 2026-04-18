"""Centralized configuration for adversarial texture optimization."""
import os

# ─── Project Paths ───
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Blender scenes
BLEND_FILES = {
    "airport": os.path.join(PROJECT_ROOT, "机场起飞.blend"),
    "runway":  os.path.join(PROJECT_ROOT, "跑道起飞.blend"),
}

# Exported meshes
MESH_DIR = os.path.join(PROJECT_ROOT, "meshes")
MESH_FILES = {
    "airport": os.path.join(MESH_DIR, "airport_merged.obj"),
    "runway":  os.path.join(MESH_DIR, "runway_merged.obj"),
}

# Background images
BG_DIR = os.path.join(PROJECT_ROOT, "backgrounds")

# YOLO
YOLO_WEIGHTS = os.path.join(PROJECT_ROOT, "s2", "weights", "best.pt")
LABEL_DIR    = os.path.join(PROJECT_ROOT, "labels")
NUM_CLASSES  = 20
TARGET_CLASS = 13  # airplane

# Checkpoints & results
CKPT_DIR   = os.path.join(PROJECT_ROOT, "checkpoints")
RESULT_DIR = os.path.join(PROJECT_ROOT, "results")

# ─── Scene Config ───
OBJECT_NAMES    = list("abcdefghij")
LOOK_AT_OBJECT  = "a"

SCENES = [
    {"name": "airport", "blend": BLEND_FILES["airport"],
     "mesh": MESH_FILES["airport"], "radius": 6},
    {"name": "runway",  "blend": BLEND_FILES["runway"],
     "mesh": MESH_FILES["runway"],  "radius": 350},
]

# ─── Camera ───
YAW_ANGLES   = list(range(0, 360, 30))   # 12 angles: 0, 30, ..., 330
ELEVATION_DEG = 60.0
NUM_VIEWS     = len(YAW_ANGLES)           # 12
TOTAL_VIEWS   = NUM_VIEWS * len(SCENES)   # 24

# Default FOV (overridden by Blender extraction if available)
DEFAULT_FOV_DEG = 39.6   # ~50 mm lens on 36 mm sensor

# ─── Texture ───
TEXTURE_SIZE = 512
RENDER_SIZE  = 736   # matches YOLO input size

# ─── Loss Weights ───
LAMBDA_CLS = 1.0
LAMBDA_OBJ = 0.5
LAMBDA_TV  = 0.005

# ─── Optimization ───
LEARNING_RATE   = 0.01
TOTAL_STEPS     = 1500
WARMUP_STEPS    = 100
VIEWS_PER_STEP  = 6
TOPK_CLS        = 50
CHUNK_SIZE      = 4   # views per YOLO forward (reduce if OOM)

# ─── Validation ───
VAL_INTERVAL         = 100
EARLY_STOP_THRESHOLD = 0.05   # stop if max class-13 conf < this

# ─── Device ───
DEVICE = "cuda"

# ─── Create dirs on import ───
for _d in (MESH_DIR, BG_DIR, CKPT_DIR, RESULT_DIR):
    os.makedirs(_d, exist_ok=True)
