"""Moved to shared/so101/so101_common.py. Kept so that `from common import ...` still works."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "so101"))
import so101_common
from so101_common import *

TASK = so101_common.load_task("lego_box").instruction


def repo_id_for(cfg, session: str) -> str:
    return so101_common.repo_id_for(cfg, "lego_box", session)
