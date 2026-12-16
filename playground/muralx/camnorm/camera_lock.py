"""Lock UVC camera controls (exposure, white balance, focus, gain) with v4l2-ctl, and restore them later.

Auto exposure / white balance / focus make the same scene look different from minute to minute, which no fixed
correction can undo. At calibration the current automatic values are frozen into manual ones and recorded; every
session re-applies exactly those values. Controls a camera does not have are listed as "unlocked".
"""

from __future__ import annotations

import re
import shutil
import subprocess

# Each entry: (canonical name, kernel spellings, value meaning "manual").
AUTO_CONTROLS = [
    ("auto_exposure", ("auto_exposure", "exposure_auto"), 1),  # 1 = manual mode
    ("white_balance_automatic", ("white_balance_automatic", "white_balance_temperature_auto"), 0),
    ("focus_automatic_continuous", ("focus_automatic_continuous", "focus_auto"), 0),
    ("exposure_dynamic_framerate", ("exposure_dynamic_framerate", "exposure_auto_priority"), 0),
]
VALUE_CONTROLS = [
    ("exposure_time_absolute", ("exposure_time_absolute", "exposure_absolute")),
    ("white_balance_temperature", ("white_balance_temperature",)),
    ("focus_absolute", ("focus_absolute",)),
    ("gain", ("gain",)),
    ("brightness", ("brightness",)),
    ("contrast", ("contrast",)),
    ("saturation", ("saturation",)),
    ("sharpness", ("sharpness",)),
    ("backlight_compensation", ("backlight_compensation",)),
    ("power_line_frequency", ("power_line_frequency",)),
]


class CameraLockError(RuntimeError):
    pass


def _v4l2(*args: str) -> str:
    if shutil.which("v4l2-ctl") is None:
        raise CameraLockError("v4l2-ctl not found; install v4l-utils (apt install v4l-utils)")
    r = subprocess.run(["v4l2-ctl", *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise CameraLockError(f"v4l2-ctl {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def read_controls(device: str) -> dict[str, int]:
    out = _v4l2("-d", device, "--list-ctrls")
    vals = {}
    for m in re.finditer(r"^\s*(\w+)\s+0x[0-9a-f]+\s+\(\w+\)\s*:.*?value=(-?\d+)", out, re.M):
        vals[m.group(1)] = int(m.group(2))
    return vals


def _set(device: str, name: str, value: int) -> None:
    _v4l2("-d", device, "--set-ctrl", f"{name}={value}")


def _spelling(available: dict[str, int], spellings: tuple[str, ...]) -> str | None:
    return next((s for s in spellings if s in available), None)


def lock(device: str) -> tuple[dict[str, int], list[str]]:
    """Freeze the camera's current automatic settings. Returns (controls to record, canonical names not lockable)."""
    before = read_controls(device)
    controls, unlocked = {}, []
    for name, spellings, manual in AUTO_CONTROLS:
        s = _spelling(before, spellings)
        if s is None:
            if name != "exposure_dynamic_framerate":
                unlocked.append(name)
            continue
        try:
            _set(device, s, manual)
            controls[s] = manual
        except CameraLockError:
            unlocked.append(name)
    # Read the values the automatics had settled on, now frozen, and record them.
    after = read_controls(device)
    for name, spellings in VALUE_CONTROLS:
        s = _spelling(after, spellings)
        if s is not None:
            controls[s] = after[s]
    return controls, unlocked


def apply(device: str, controls: dict[str, int]) -> list[str]:
    """Re-apply recorded controls (auto switches first). Returns the names whose read-back differs."""
    auto_names = {s for _, sp, _ in AUTO_CONTROLS for s in sp}
    order = [k for k in controls if k in auto_names] + [k for k in controls if k not in auto_names]
    for k in order:
        try:
            _set(device, k, controls[k])
        except CameraLockError:
            pass
    now = read_controls(device)
    return [k for k, v in controls.items() if now.get(k) != v]
