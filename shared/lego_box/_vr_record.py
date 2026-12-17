"""Run vr-teleop-kit's record_so101.py with lego_box's cameras. Started by record.py, not by hand.

The kit recorder builds its own camera configs (no USB format, OpenCV's default backend) and has no
flag for the teleop stale timeout. Both are replaced here before calling its main(), so the kit
itself stays unmodified:
- cameras: common.camera_configs() for the config in LEGO_BOX_CONFIG;
- teleop: xr_frame_stale_timeout_s from LEGO_BOX_STALE_TIMEOUT_S, if set.
Command-line arguments are the kit recorder's own.
"""

from __future__ import annotations

import functools
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT_EXAMPLES = HERE.parent / "vr_teleop" / "vr-teleop-kit" / "examples"
sys.path.insert(0, str(HERE))
from common import camera_configs, load_config  # noqa: E402

sys.path.insert(0, str(KIT_EXAMPLES))  # record_so101 imports teleop_so101 from its own folder
import record_so101  # noqa: E402

cameras = camera_configs(load_config(os.environ["LEGO_BOX_CONFIG"]))
record_so101.build_camera_configs = lambda *args, **kwargs: cameras

stale_timeout = os.environ.get("LEGO_BOX_STALE_TIMEOUT_S")
if stale_timeout:
    record_so101.SO101QuestTeleoperatorConfig = functools.partial(
        record_so101.SO101QuestTeleoperatorConfig, xr_frame_stale_timeout_s=float(stale_timeout)
    )

sys.argv[0] = str(KIT_EXAMPLES / "record_so101.py")
record_so101.main()
