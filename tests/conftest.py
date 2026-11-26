"""Point the strict engine config loaders at the tracked configs before tests import the package."""
import os
from pathlib import Path

CONFIGS_DIR = Path(__file__).resolve().parents[1] / "configs"

os.environ["FLEXIBLE_REP_COUNTER_CONFIG"] = str(CONFIGS_DIR / "yolo_2d.toml")
os.environ["FLEXIBLE_REP_COUNTER_3D_CONFIG"] = str(CONFIGS_DIR / "nlf_3d.toml")
