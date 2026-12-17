"""Run vr-teleop-kit's record_so101.py with lego_box's settings. Started by record.py, not by hand.

Parts of the kit recorder are replaced before calling its main(), so the kit itself stays unmodified:
- cameras: common.camera_configs() for the config in LEGO_BOX_CONFIG (USB format, V4L2 backend);
- teleop: xr_frame_stale_timeout_s from LEGO_BOX_STALE_TIMEOUT_S, if set;
- episode buttons: the kit's watcher connects to the wss:// relay without an SSL context, so with
  the relay's self-signed certificate it never connects and B/Y do nothing. It is replaced by one
  that accepts the certificate and needs only the B button of the hand driving the arm
  (see CONTROLS);
- return to rest: tapping B while recording first ramps the arm to the rest pose (the teleop's own
  "go home" ramp, so it is recorded as normal actions), then saves the episode;
- idle start trimmed: frames are written only from IDLE_PREROLL_S before the first motion, so an
  episode does not begin with seconds of a still arm;
- an empty episode is not saved: ending the session while READY no longer crashes on save.
Command-line arguments are the kit recorder's own.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import ssl
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT_EXAMPLES = HERE.parent / "vr_teleop" / "vr-teleop-kit" / "examples"
sys.path.insert(0, str(HERE))
from common import camera_configs, load_config  # noqa: E402

sys.path.insert(0, str(KIT_EXAMPLES))  # record_so101 imports teleop_so101 from its own folder
import record_so101  # noqa: E402
import websockets  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.keyboard_input import apply_recording_control  # noqa: E402
from vr_teleop_kit.lerobot.so101_quest_teleop import ARM_DOFS, SO101QuestTeleoperator  # noqa: E402

logger = logging.getLogger("lego_box")

HOLD_S = 1.0  # B held at least this long is a "hold", shorter is a "tap"
B_BUTTON_INDEX = record_so101.EPISODE_BUTTON_INDEX  # B on the right controller, Y on the left
RAMP_START_TIMEOUT_S = 1.0  # no ramp by then (no fresh xr_frames): save without returning
RAMP_SETTLE_S = 0.3  # keep recording this long at rest after the ramp ends
IDLE_MOTION_THRESHOLD = 2.0  # degrees (gripper: 0–100 units) from the episode's first action
IDLE_PREROLL_S = 0.3  # still frames kept before the first motion

CONTROLS = """
──────────── lego_box recording controls ────────────
  Only the B button of the controller driving the arm (Y if you drive with the left hand).
  READY      teleop is live, nothing is saved
             tap B   → start recording
             hold B  → end the session (1 s)
  RECORDING  tap B   → arm returns to rest (~2 s, recorded), then the episode is SAVED
             hold B  → DISCARD the episode and go back to READY (1 s)
  Keyboard (terminal): → save · ← discard · Esc end the session (saves a recording episode)
  Still frames before the first motion are not recorded (except the last 0.3 s).
  The terminal shows READY / RECORDING; the headset does not.
──────────────────────────────────────────────────────
"""

# --- cameras and teleop config ---------------------------------------------------------------

cameras = camera_configs(load_config(os.environ["LEGO_BOX_CONFIG"]))
record_so101.build_camera_configs = lambda *args, **kwargs: cameras

stale_timeout = os.environ.get("LEGO_BOX_STALE_TIMEOUT_S")
if stale_timeout:
    record_so101.SO101QuestTeleoperatorConfig = functools.partial(
        record_so101.SO101QuestTeleoperatorConfig, xr_frame_stale_timeout_s=float(stale_timeout)
    )

# --- phase tracking -------------------------------------------------------------------------
# record() calls record_loop with a dataset while recording, and without one in the kit's READY
# gate. Wrapped before main() installs the gate, so the gate calls this wrapper.

phase = {"recording": False, "episode_started": False}
lerobot_record = record_so101.lerobot_record
_orig_record_loop = lerobot_record.record_loop


def _tracked_record_loop(*args, **kwargs):
    phase["recording"] = kwargs.get("dataset") is not None
    if phase["recording"]:
        phase["episode_started"] = True
    try:
        return _orig_record_loop(*args, **kwargs)
    finally:
        phase["recording"] = False


lerobot_record.record_loop = _tracked_record_loop

# --- return to rest ---------------------------------------------------------------------------
# The teleop's thumbstick click starts a "go home" ramp inside _update_arm(); it then owns qpos, so
# the ramp is what get_action() returns and what gets recorded. A request from the button watcher
# starts the same ramp on the next xr_frame.

ramp = {"requested": False, "teleop": None}
_orig_update_arm = SO101QuestTeleoperator._update_arm


def _update_arm(self, ctrl, yaw_now, gap_s):
    ramp["teleop"] = self
    arm = self._arm
    if ramp["requested"] and ctrl is not None and not arm["ramp_active"]:
        ramp["requested"] = False
        arm["ramp_start_q"] = arm["qpos"][:ARM_DOFS].copy()
        arm["ramp_target_q"] = np.asarray(self.config.rest_qpos, dtype=float)
        arm["ramp_start_t"] = time.perf_counter()
        arm["ramp_active"] = True
    return _orig_update_arm(self, ctrl, yaw_now, gap_s)


SO101QuestTeleoperator._update_arm = _update_arm


async def _return_then_save(events: dict) -> None:
    """Ramp to rest, wait for it to end, then end the episode (it is saved)."""
    ramp["requested"] = True
    deadline = time.monotonic() + RAMP_START_TIMEOUT_S
    teleop = ramp["teleop"]
    while not (teleop and teleop._arm["ramp_active"]):
        if time.monotonic() > deadline or not phase["recording"]:
            ramp["requested"] = False
            logger.warning("return to rest did not start, saving the episode where it is")
            events["exit_early"] = True
            return
        await asyncio.sleep(0.02)
        teleop = ramp["teleop"]
    while teleop._arm["ramp_active"] and phase["recording"]:
        await asyncio.sleep(0.02)
    await asyncio.sleep(RAMP_SETTLE_S)
    if phase["recording"] and not events.get("rerecord_episode"):
        logger.info("at rest → saving the episode")
        events["exit_early"] = True


# --- episode buttons ------------------------------------------------------------------------


def _drive_hand() -> str:
    argv = sys.argv[1:]
    return argv[argv.index("--hand") + 1] if "--hand" in argv else "right"


def _ssl_context(url: str):
    if not url.startswith("wss://"):
        return None
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # the relay's certificate is self-signed
    return ctx


def _on_tap(events: dict, returning: dict) -> None:
    if not phase["recording"]:
        logger.info("B tap → start recording")
        events["exit_early"] = True
    elif returning["task"] is None or returning["task"].done():
        logger.info("B tap → returning to rest, then saving the episode")
        returning["task"] = asyncio.get_running_loop().create_task(_return_then_save(events))
    else:
        logger.info("B tap ignored: already returning to rest")


def _on_hold(events: dict) -> None:
    if phase["recording"]:
        logger.info("B hold → discard the episode")
        events["rerecord_episode"] = True
        events["exit_early"] = True
    else:
        logger.info("B hold → end the session")
        events["stop_recording"] = True
        events["exit_early"] = True


def start_episode_buttons(ws_url: str, events: dict) -> None:
    """Watch the drive hand's B button on a second relay connection: tap vs hold (see CONTROLS)."""
    hand = _drive_hand()
    ssl_ctx = _ssl_context(ws_url)

    async def watch() -> None:
        pressed_at = None  # monotonic time of the press, None while released
        hold_fired = False
        connected_once = False
        last_error = None
        returning = {"task": None}
        while True:
            try:
                async with websockets.connect(ws_url, ssl=ssl_ctx) as ws:
                    if not connected_once:
                        logger.info("episode buttons: connected to the relay (%s hand)", hand)
                        connected_once = True
                    async for raw in ws:
                        try:
                            msg = json.loads(raw)
                        except ValueError:
                            continue
                        if msg.get("type") == "record_control":  # web UI session controls
                            control = {"end_episode": "right", "rerecord": "left", "stop": "esc"}.get(
                                msg.get("action")
                            )
                            if control:
                                apply_recording_control(control, events)
                            continue
                        if msg.get("type") != "xr_frame":
                            continue
                        buttons = ((msg.get("controllers") or {}).get(hand) or {}).get("buttons") or []
                        down = len(buttons) > B_BUTTON_INDEX and bool(buttons[B_BUTTON_INDEX].get("p"))
                        now = time.monotonic()
                        if down and pressed_at is None:
                            pressed_at, hold_fired = now, False
                        elif down and not hold_fired and now - pressed_at >= HOLD_S:
                            hold_fired = True  # fire while still held, so the operator knows
                            _on_hold(events)
                        elif not down and pressed_at is not None:
                            if not hold_fired:
                                _on_tap(events, returning)
                            pressed_at = None
            except Exception as exc:  # relay restarting or not up yet: retry, but say so once
                if repr(exc) != last_error:
                    logger.warning("episode buttons: relay connection failed (%r), retrying", exc)
                    last_error = repr(exc)
                await asyncio.sleep(1.0)

    threading.Thread(target=lambda: asyncio.run(watch()), name="lego-box-buttons", daemon=True).start()


record_so101.start_vr_episode_buttons = start_episode_buttons

# --- trim the idle start ----------------------------------------------------------------------
# Until any action value moves IDLE_MOTION_THRESHOLD away from the episode's first action, frames
# are held in a short pre-roll buffer instead of being written. Timestamps come from the frame index,
# so the episode simply starts later.

idle = {"reference": None, "moved": False, "preroll": deque()}


def _reset_idle() -> None:
    idle["reference"], idle["moved"] = None, False
    idle["preroll"].clear()


_orig_add_frame = LeRobotDataset.add_frame


def _add_frame(self, frame: dict) -> None:
    if idle["moved"]:
        return _orig_add_frame(self, frame)
    action = np.asarray(frame["action"], dtype=float)
    if idle["reference"] is None:
        idle["reference"] = action
        idle["preroll"] = deque(maxlen=max(1, round(IDLE_PREROLL_S * self.fps)))
    if np.abs(action - idle["reference"]).max() <= IDLE_MOTION_THRESHOLD:
        idle["preroll"].append(frame)
        return None
    idle["moved"] = True
    for held in idle["preroll"]:
        _orig_add_frame(self, held)
    idle["preroll"].clear()
    return _orig_add_frame(self, frame)


LeRobotDataset.add_frame = _add_frame

_orig_clear_episode_buffer = LeRobotDataset.clear_episode_buffer


def _clear_episode_buffer(self, *args, **kwargs):
    _reset_idle()
    return _orig_clear_episode_buffer(self, *args, **kwargs)


LeRobotDataset.clear_episode_buffer = _clear_episode_buffer

# --- skip saving an empty episode -----------------------------------------------------------
# Ending the session from READY leaves record() calling save_episode() with no frames.

_orig_save_episode = LeRobotDataset.save_episode


def _save_episode(self, episode_data=None, *args, **kwargs):
    if episode_data is None:
        moved = idle["moved"]
        _reset_idle()
        started, phase["episode_started"] = phase["episode_started"], False
        if not self.has_pending_frames():
            if not moved and started:
                logger.warning("the arm never moved in this episode: nothing saved")
            else:
                logger.info("no frames in this episode, nothing to save")
            return None
    return _orig_save_episode(self, episode_data, *args, **kwargs)


LeRobotDataset.save_episode = _save_episode

# --- our controls banner, printed after the kit's (which describes its B/Y scheme) ----------

_orig_record = lerobot_record.record


def _record(cfg):
    print(CONTROLS, flush=True)
    return _orig_record(cfg)


lerobot_record.record = _record

if __name__ == "__main__":
    sys.argv[0] = str(KIT_EXAMPLES / "record_so101.py")
    record_so101.main()
