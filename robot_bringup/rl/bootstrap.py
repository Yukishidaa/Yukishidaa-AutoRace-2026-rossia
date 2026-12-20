"""Allow direct execution from the workspace without copying model definitions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for folder in ("scripts", "rl_benchmark"):
    sys.path.insert(0, str(ROOT / "robot_bringup" / folder))
