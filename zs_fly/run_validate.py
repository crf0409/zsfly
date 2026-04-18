"""Wrapper to run validate.py inside Blender with conda packages.

Usage: blender --background --python-use-system-env --python run_validate.py -- [texture_path]
"""
import sys
# Inject conda site-packages + ultralytics path before any other imports
sys.path.insert(0, "/home/siton02/miniconda3/envs/crf_torch/lib/python3.11/site-packages")
sys.path.insert(0, "/home/siton02/md0/crf/ktsb/RTDETR-main")

import os
project_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_dir)
sys.path.insert(0, project_dir)

# Parse args after "--"
argv = sys.argv
if "--" in argv:
    args = argv[argv.index("--") + 1:]
    texture_path = args[0] if args else None
else:
    texture_path = None

from validate import validate
validate(texture_path)
