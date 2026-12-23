"""Offline tests: no robot, no camera. Run with `pytest shared/robot_calibration/tests`."""

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
REPO_ROOT = TOOLS.parents[1]
for folder in (TOOLS, TOOLS.parent / "lego_box"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
