"""Recording behaviour shared by the VR and leader-arm recorders. Importing it installs it:

- phase tracking: `phase["state"]` is "ready" (waiting to start an episode), "recording", or "busy"
  (starting up, or saving an episode: controls are ignored until READY);
- a large READY banner, so it is hard to miss which phase you are in;
- idle start trimmed: frames are written only from IDLE_PREROLL_S before the first motion, so an
  episode does not begin with seconds of a still arm;
- rest check: an episode that starts or ends more than REST_TOLERANCE from REST_POSE gets a warning
  (it is still saved);
- an empty episode is not saved: ending the session while READY no longer crashes on save.

`install_start_gate()` adds a READY phase before every episode (the VR recorder uses the kit's own).
`record_with_viewer()` runs record() with a Rerun viewer it starts and closes itself.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np
from common import REST_POSE, REST_TOLERANCE
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_record

logger = logging.getLogger("lego_box")

IDLE_MOTION_THRESHOLD = 2.0  # degrees (gripper: 0–100 units) from the episode's first action
IDLE_PREROLL_S = 0.3  # still frames kept before the first motion
START_GATE_MAX_S = 24 * 3600  # READY lasts until the operator starts the episode
VIEWER_PORT = 9876  # Rerun's default gRPC port


def rest_offsets(pose: dict[str, float]) -> list[str]:
    """Joints farther than REST_TOLERANCE from REST_POSE, e.g. ["elbow_flex +14"]."""
    return [
        f"{name.removesuffix('.pos')} {pose[name] - rest:+.0f}"
        for name, rest in REST_POSE.items()
        if name in pose and abs(pose[name] - rest) > REST_TOLERANCE
    ]


# --- phase tracking -------------------------------------------------------------------------
# record() calls record_loop with a dataset while recording, and without one in the READY gate
# (long) and the reset phase (0 s, since the gate replaces it). Installed before any gate, so a
# gate calls this wrapper. Between loops (saving an episode, encoding its videos) the state is
# "busy". Each recorder sets `ready_hint` to its own controls.

phase = {"state": "busy", "episode_started": False, "saved": 0, "ready_hint": ""}
_orig_record_loop = lerobot_record.record_loop


def _ready_banner() -> str:
    bar = "█" * 64
    saved = f"{phase['saved']} saved this session"
    return f"\n\n\n{bar}\n\n    READY   ·   {saved}   ·   {phase['ready_hint']}\n\n{bar}\n\n"


def _tracked_record_loop(*args, **kwargs):
    events = kwargs.get("events") or {}
    if kwargs.get("dataset") is not None:
        phase["state"] = "recording"
        phase["episode_started"] = True
    elif kwargs.get("control_time_s", 0) > 0:  # the READY gate
        events["exit_early"] = False  # drop a start/save pressed while we were busy
        phase["state"] = "ready"
        print(_ready_banner(), flush=True)
    try:
        return _orig_record_loop(*args, **kwargs)
    finally:
        if phase["state"] == "recording":
            print("\n    … episode ended: saving, wait for READY …\n", flush=True)
        phase["state"] = "busy"


lerobot_record.record_loop = _tracked_record_loop


def install_start_gate(recording: str) -> None:
    """Before each episode, run the same loop without a dataset (teleop live, nothing written)
    until the operator ends it with the "next" control (→ on the keyboard)."""
    orig = lerobot_record.record_loop

    def gated_record_loop(*args, **kwargs):
        events = kwargs.get("events") or {}
        if not args and kwargs.get("dataset") is not None and not events.get("stop_recording"):
            gate_kwargs = {k: v for k, v in kwargs.items() if k != "dataset"}
            gate_kwargs["control_time_s"] = START_GATE_MAX_S
            orig(**gate_kwargs)
            events["rerecord_episode"] = False  # "discard" while READY has nothing to discard
            if events.get("stop_recording"):
                return None
            print(recording, flush=True)
        return orig(*args, **kwargs)

    lerobot_record.record_loop = gated_record_loop


# --- idle start trim + rest check -----------------------------------------------------------
# Until any action value moves IDLE_MOTION_THRESHOLD away from the episode's first action, frames
# are held in a short pre-roll buffer instead of being written. Timestamps come from the frame index,
# so the episode simply starts later. The first and last written states feed the rest check.

episode = {"reference": None, "moved": False, "preroll": deque(), "first": None, "last": None}


def _reset_episode() -> None:
    episode.update(reference=None, moved=False, first=None, last=None)
    episode["preroll"].clear()


_orig_add_frame = LeRobotDataset.add_frame


def _write(dataset: LeRobotDataset, frame: dict) -> None:
    if episode["first"] is None:
        episode["first"] = frame["observation.state"]
    episode["last"] = frame["observation.state"]
    _orig_add_frame(dataset, frame)


def _add_frame(self, frame: dict) -> None:
    if episode["moved"]:
        return _write(self, frame)
    action = np.asarray(frame["action"], dtype=float)
    if episode["reference"] is None:
        episode["reference"] = action
        episode["preroll"] = deque(maxlen=max(1, round(IDLE_PREROLL_S * self.fps)))
    if np.abs(action - episode["reference"]).max() <= IDLE_MOTION_THRESHOLD:
        episode["preroll"].append(frame)
        return None
    episode["moved"] = True
    for held in episode["preroll"]:
        _write(self, held)
    episode["preroll"].clear()
    return _write(self, frame)


LeRobotDataset.add_frame = _add_frame

_orig_clear_episode_buffer = LeRobotDataset.clear_episode_buffer


def _clear_episode_buffer(self, *args, **kwargs):
    _reset_episode()
    return _orig_clear_episode_buffer(self, *args, **kwargs)


LeRobotDataset.clear_episode_buffer = _clear_episode_buffer


def _check_rest(dataset: LeRobotDataset) -> None:
    names = dataset.features["observation.state"]["names"]
    for when in ("first", "last"):
        if episode[when] is None:
            continue
        off = rest_offsets(dict(zip(names, np.asarray(episode[when], dtype=float), strict=True)))
        if off:
            logger.warning(
                "episode %s away from the rest pose: %s (saved anyway)",
                "started" if when == "first" else "ended",
                ", ".join(off),
            )


# --- skip saving an empty episode -----------------------------------------------------------
# Ending the session from READY leaves record() calling save_episode() with no frames.

_orig_save_episode = LeRobotDataset.save_episode


def _save_episode(self, episode_data=None, *args, **kwargs):
    if episode_data is None:
        moved = episode["moved"]
        started, phase["episode_started"] = phase["episode_started"], False
        if not self.has_pending_frames():
            _reset_episode()
            if not moved and started:
                logger.warning("the arm never moved in this episode: nothing saved")
            else:
                logger.info("no frames in this episode, nothing to save")
            return None
        _check_rest(self)
        _reset_episode()
        result = _orig_save_episode(self, episode_data, *args, **kwargs)
        phase["saved"] += 1
        return result
    return _orig_save_episode(self, episode_data, *args, **kwargs)


LeRobotDataset.save_episode = _save_episode


# --- Rerun viewer that closes with the session --------------------------------------------------
# LeRobot's own viewer (rr.spawn) is a detached process that stays open after recording. Starting
# it here instead, and pointing record() at it, lets us close it at the end.


def record_with_viewer(record_fn, cfg):
    """Call record_fn(cfg); with display_data, inside a Rerun viewer that is closed afterwards.

    The `rerun` command is a wrapper that starts the real viewer as its child, so the viewer runs
    in its own process group and the whole group is stopped at the end."""
    if not cfg.display_data:
        return record_fn(cfg)
    rerun = Path(sys.executable).with_name("rerun")
    viewer = subprocess.Popen(
        [
            str(rerun) if rerun.exists() else shutil.which("rerun") or "rerun",
            "--port",
            str(VIEWER_PORT),
            "--memory-limit",
            "10%",
        ],
        start_new_session=True,
    )
    cfg.display_ip, cfg.display_port = "127.0.0.1", VIEWER_PORT
    try:
        return record_fn(cfg)
    finally:
        _stop_group(viewer)


def _stop_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except ProcessLookupError:
        pass  # already gone (e.g. the operator closed the window)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
