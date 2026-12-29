"""Recording sessions: check the rig still matches its calibration, lock the cameras, stamp what gets recorded.

    python -m camnorm session start --calibration calibs/rig_b.json   # before lerobot-record
    python -m camnorm session stamp outputs/datasets/my_raw_dataset    # after it

``start`` re-applies the calibrated camera controls and checks that the overhead camera has not moved (its normalized
view must still line up with the clean plate). ``stamp`` writes ``meta/camnorm.json`` into the raw dataset, naming
the rig and calibration, so ``render`` later uses the right one.
"""

from __future__ import annotations

import datetime as _dt
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import camera_lock
from .calibration import RigCalibration
from .measure import CalibrationError
from .pipeline import Pipeline
from .profile import Profile
from .render import read_stamp, write_stamp

REPO = Path(__file__).resolve().parents[3]
SESSION_FILE = REPO / "outputs" / "camnorm" / "session.json"


def grab(device: str, size=(640, 480), settle: int = 10) -> np.ndarray:
    """One RGB frame from a V4L2 camera, after letting it settle."""
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise CalibrationError(f"cannot open camera {device}")
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        frame = None
        for _ in range(settle):
            ok, frame = cap.read()
            time.sleep(0.03)
        if frame is None or not ok:
            raise CalibrationError(f"camera {device} returned no frame")
        if (frame.shape[1], frame.shape[0]) != tuple(size):
            raise CalibrationError(f"camera {device} gives {frame.shape[1]}x{frame.shape[0]}, calibrated at {size}")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def drift(pipe: Pipeline, top_frame: np.ndarray) -> dict[str, float]:
    """How far the overhead view has moved / changed colour relative to the calibration's clean plate."""
    if pipe.plate is None:
        return {}
    now = pipe.process(top_frame, "top", upto="colour")
    care = pipe.region & ~pipe.keep
    # Zero-mean texture inside a feathered mask: the mask's own edge is the same in both images and must not
    # dominate the correlation (it would always say "no shift").
    soft = cv2.GaussianBlur(cv2.erode(care.astype(np.float32), np.ones((9, 9), np.uint8)), (0, 0), 6)
    soft *= cv2.createHanningWindow(care.shape[::-1], cv2.CV_32F)

    def prep(img):
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return (g - g[care].mean()) * soft

    (dx, dy), _ = cv2.phaseCorrelate(prep(pipe.plate), prep(now))
    diff = np.abs(now.astype(np.int16) - pipe.plate.astype(np.int16))[care]
    return {"shift_px": float(np.hypot(dx, dy)), "colour_diff": float(np.median(diff))}


def start(calibration: str | Path, profile: str | Path | None = None, devices: dict[str, str] | None = None,
          check_drift: bool = True, max_shift_px: float = 1.5) -> dict[str, Any]:
    calib = RigCalibration.load(calibration)
    prof = Profile.load(profile or f"{calib.profile_name}_v{calib.profile_version}")
    calib.check_profile(prof)
    devices = {**calib.devices, **(devices or {})}
    report: dict[str, Any] = {"rig": calib.rig, "calibration": str(Path(calibration).resolve()),
                              "calibration_hash": calib.hash, "for_profile": prof.id,
                              "for_profile_hash": prof.hash, "devices": devices,
                              "started": _dt.datetime.now().isoformat(timespec="seconds")}
    if prof.steps.camera_lock:
        report["controls_not_applied"] = {cam: camera_lock.apply(devices[cam], calib.controls.get(cam, {}))
                                          for cam in ("top", "wrist") if calib.controls.get(cam)}
        bad = {k: v for k, v in report["controls_not_applied"].items() if v}
        if bad:
            raise CalibrationError(f"camera controls did not stick: {bad}; is this the same camera model?")
    if check_drift:
        d = drift(Pipeline(prof, calib), grab(devices["top"], tuple(calib.raw_size)))
        report["drift"] = d
        if d and d["shift_px"] > max_shift_px:
            raise CalibrationError(f"the overhead view moved {d['shift_px']:.1f} px since calibration (max "
                                   f"{max_shift_px}); the camera or the arm was bumped. Recalibrate this rig")
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    SESSION_FILE.write_text(json.dumps(report, indent=1) + "\n")
    return report


def current() -> dict[str, Any]:
    if not SESSION_FILE.exists():
        raise CalibrationError("no session; run `python -m camnorm session start --calibration ...` first")
    return json.loads(SESSION_FILE.read_text())


def stamp(dataset_root: str | Path, session: dict[str, Any] | None = None) -> dict[str, Any]:
    s = session or current()
    root = Path(dataset_root)
    if not (root / "meta" / "info.json").exists():
        raise CalibrationError(f"{root} is not a LeRobot dataset")
    old = read_stamp(root)
    if old and old.get("calibration_hash") not in (None, s["calibration_hash"]):
        raise CalibrationError(f"{root} is already stamped with calibration {old['calibration_hash']}")
    st = {k: s[k] for k in ("rig", "calibration", "calibration_hash", "for_profile", "for_profile_hash")}
    st["stamped"] = _dt.datetime.now().isoformat(timespec="seconds")
    write_stamp(root, st)
    return st
