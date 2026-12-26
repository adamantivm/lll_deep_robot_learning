"""Run vr-teleop-kit's record_so101.py with lego_box's settings. Started by record.py, not by hand.

Parts of the kit recorder are replaced before calling its main(), so the kit itself stays unmodified:
- cameras: common.camera_configs() for the config in LEGO_BOX_CONFIG (USB format, V4L2 backend);
- teleop: xr_frame_stale_timeout_s from LEGO_BOX_STALE_TIMEOUT_S, if set;
- episode buttons: the kit's watcher connects to the wss:// relay without an SSL context, so with
  the relay's self-signed certificate it never connects and B/Y do nothing. It is replaced by one
  that accepts the certificate and needs only the B button of the hand driving the arm
  (see CONTROLS); B is ignored while an episode is being saved (wait for READY);
- park and unpark, two smooth ramps of the arm to a pose (see "Ramps" below):
  - park = to the rest pose (SO101_REST_POSE, from common.REST_POSE). Tapping B while recording
    parks the arm, then saves the episode; a discard parks it DISCARD_PARK_DELAY_S later;
  - unpark = to the unpark pose (LEGO_BOX_UNPARK_POSE, from common.UNPARK_POSE; only with
    record.py --unpark). Each recorded episode starts with it, and teleop continues from there;
- IK joint limits widened to include the rest and unpark poses: the folded arm is outside the URDF
  limits, and the IK would otherwise snap it inside them (a ~10° wrist flick) when teleop engages.
Idle-start trim, the rest check and skipping empty episodes come from _recording.py.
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
KIT_EXAMPLES = HERE.parent / "vr_teleop" / "vr-teleop-kit" / "examples"
sys.path.insert(0, str(HERE))
from _recording import phase
from common import camera_configs, load_config

sys.path.insert(0, str(KIT_EXAMPLES))  # record_so101 imports teleop_so101 from its own folder
import record_so101
import websockets
from lerobot.utils.keyboard_input import apply_recording_control
from vr_teleop_kit.ik.so101_ik import SO101IKSolver
from vr_teleop_kit.ik.so101_model import DEFAULT_Q_REST
from vr_teleop_kit.lerobot.so101_quest_teleop import ARM_DOFS, SO101QuestTeleoperator
from vr_teleop_kit.lerobot.so101_utils import parse_rest_pose_env

logger = logging.getLogger("lego_box")

HOLD_S = 1.0  # B held at least this long is a "hold", shorter is a "tap"
B_BUTTON_INDEX = record_so101.EPISODE_BUTTON_INDEX  # B on the right controller, Y on the left
RAMP_START_TIMEOUT_S = 1.0  # a ramp that hasn't started by then (no fresh xr_frames) is given up
PARK_SETTLE_S = 0.3  # after parking, keep recording this long at rest before saving
DISCARD_PARK_DELAY_S = 3.0  # after a discard, wait this long, then park
READY_WAIT_S = 30.0  # after a discard, don't park if READY hasn't come by then
IK_POSE_MARGIN_RAD = np.radians(2.0)  # IK limits reach this far past the rest and unpark poses

CONTROLS = """
──────────── lego_box recording controls ────────────
  Only the B button of the controller driving the arm (Y if you drive with the left hand).
  READY      teleop is live, nothing is saved
             tap B   → start recording{unpark}
             hold B  → end the session (1 s)
  RECORDING  tap B   → the arm parks (back to rest, recorded), then the episode is SAVED
             hold B  → DISCARD the episode (1 s); 3 s later the arm parks
  SAVING     B is ignored: wait for the READY banner
  Keyboard (terminal): → save · ← discard · Esc end the session (saves a recording episode)
  Rest pose: fully folded, wrist up, gripper open. Episodes start and end there.
  Still frames before the first motion are not recorded (except the last 0.3 s).
  The terminal shows READY / RECORDING / saving; the headset does not.
──────────────────────────────────────────────────────
"""
UNPARK_CONTROLS = (
    "; the arm first unparks (2 s, recorded:\n"
    "                       gripper pointing down), hold the grip through it"
)

# --- cameras and teleop config ---------------------------------------------------------------

cameras = camera_configs(load_config(os.environ["LEGO_BOX_CONFIG"]))
record_so101.build_camera_configs = lambda *args, **kwargs: cameras

stale_timeout = os.environ.get("LEGO_BOX_STALE_TIMEOUT_S")
if stale_timeout:
    record_so101.SO101QuestTeleoperatorConfig = functools.partial(
        record_so101.SO101QuestTeleoperatorConfig, xr_frame_stale_timeout_s=float(stale_timeout)
    )

# --- poses, and IK limits that include them ---------------------------------------------------
# Joint angles of the 5 arm joints in the IK model's frame (radians), as record.py passes them.

REST_Q = np.asarray(parse_rest_pose_env("SO101_REST_POSE", DEFAULT_Q_REST.tolist()), dtype=float)
UNPARK_Q = (  # None: unpark is off
    np.asarray(parse_rest_pose_env("LEGO_BOX_UNPARK_POSE", None), dtype=float)
    if os.environ.get("LEGO_BOX_UNPARK_POSE")
    else None
)
_orig_solver_init = SO101IKSolver.__init__


def _solver_init(self, *args, **kwargs):
    _orig_solver_init(self, *args, **kwargs)
    for q in (REST_Q, UNPARK_Q):
        if q is not None:
            self.joint_limits[:, 0] = np.minimum(self.joint_limits[:, 0], q - IK_POSE_MARGIN_RAD)
            self.joint_limits[:, 1] = np.maximum(self.joint_limits[:, 1], q + IK_POSE_MARGIN_RAD)


SO101IKSolver.__init__ = _solver_init

# --- ramps: park and unpark -------------------------------------------------------------------
# The kit teleop has a "go home" ramp (thumbstick click): inside _update_arm() it moves qpos in a
# straight line, in joint space, from where the arm is to a target pose. While it runs it owns
# qpos, so the ramp is what get_action() returns and what gets recorded. If the grip is held when
# it ends, the controller is re-anchored there, so teleop continues without a jump.
# We reuse it with our own target: ramp["target"] is picked up on the next xr_frame.

ramp = {"target": None, "teleop": None}  # target: joint angles to ramp to, None if no request
_orig_update_arm = SO101QuestTeleoperator._update_arm


def _update_arm(self, ctrl, yaw_now, gap_s):
    ramp["teleop"] = self
    arm = self._arm
    if ramp["target"] is not None and ctrl is not None and not arm["ramp_active"]:
        arm["ramp_start_q"] = arm["qpos"][:ARM_DOFS].copy()
        arm["ramp_target_q"] = ramp["target"]
        arm["ramp_start_t"] = time.perf_counter()
        arm["ramp_active"] = True
        ramp["target"] = None
    return _orig_update_arm(self, ctrl, yaw_now, gap_s)


SO101QuestTeleoperator._update_arm = _update_arm


async def _ramp_to(target: np.ndarray, state: str):
    """Start a ramp to `target` (a ramp still running finishes first). Returns the teleop running
    it, or None if it didn't start: no fresh xr_frames, or the phase left `state`."""
    teleop = ramp["teleop"]
    while teleop and teleop._arm["ramp_active"] and phase["state"] == state:
        await asyncio.sleep(0.02)
    ramp["target"] = target
    deadline = time.monotonic() + RAMP_START_TIMEOUT_S
    while not (teleop and teleop._arm["ramp_active"]):
        if time.monotonic() > deadline or phase["state"] != state:
            ramp["target"] = None
            return None
        await asyncio.sleep(0.02)
        teleop = ramp["teleop"]
    return teleop


async def _park_then_save(events: dict) -> None:
    """Park the arm, wait for it to arrive, then end the episode (it is saved)."""
    teleop = await _ramp_to(REST_Q, "recording")
    if teleop is None:
        logger.warning("parking did not start, saving the episode where it is")
        events["exit_early"] = True
        return
    while teleop._arm["ramp_active"] and phase["state"] == "recording":
        await asyncio.sleep(0.02)
    await asyncio.sleep(PARK_SETTLE_S)
    if phase["state"] == "recording" and not events.get("rerecord_episode"):
        logger.info("parked → saving the episode")
        events["exit_early"] = True


async def _park_after_discard() -> None:
    """DISCARD_PARK_DELAY_S after a discard, once READY, park the arm (not recorded)."""
    await asyncio.sleep(DISCARD_PARK_DELAY_S)
    deadline = time.monotonic() + READY_WAIT_S
    while phase["state"] != "ready":
        if phase["state"] == "recording" or time.monotonic() > deadline:
            return  # a new episode already started, or the session is ending
        await asyncio.sleep(0.05)
    if await _ramp_to(REST_Q, "ready") is None:
        logger.warning("parking did not start: click the thumbstick to park the arm")
    else:
        logger.info("parking after the discard")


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


def _on_tap(events: dict, parking: dict) -> None:
    if phase["state"] == "busy":
        logger.info("B ignored: saving the last episode, wait for READY")
    elif phase["state"] == "ready":
        logger.info("B tap → start recording")
        events["exit_early"] = True
    elif parking["task"] is None or parking["task"].done():
        logger.info("B tap → parking, then saving the episode")
        parking["task"] = asyncio.get_running_loop().create_task(_park_then_save(events))
    else:
        logger.info("B tap ignored: already parking")


def _on_hold(events: dict) -> None:
    if phase["state"] == "busy":
        logger.info("B ignored: saving the last episode, wait for READY")
    elif phase["state"] == "recording":
        logger.info("B hold → discard the episode; parking in %.0f s", DISCARD_PARK_DELAY_S)
        events["rerecord_episode"] = True
        events["exit_early"] = True
        asyncio.get_running_loop().create_task(_park_after_discard())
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
        parking = {"task": None}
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
                            control = {
                                "end_episode": "right",
                                "rerecord": "left",
                                "stop": "esc",
                            }.get(msg.get("action"))
                            if control:
                                apply_recording_control(control, events)
                            continue
                        if msg.get("type") != "xr_frame":
                            continue
                        buttons = ((msg.get("controllers") or {}).get(hand) or {}).get(
                            "buttons"
                        ) or []
                        down = len(buttons) > B_BUTTON_INDEX and bool(
                            buttons[B_BUTTON_INDEX].get("p")
                        )
                        now = time.monotonic()
                        if down and pressed_at is None:
                            pressed_at, hold_fired = now, False
                        elif down and not hold_fired and now - pressed_at >= HOLD_S:
                            hold_fired = True  # fire while still held, so the operator knows
                            _on_hold(events)
                        elif not down and pressed_at is not None:
                            if not hold_fired:
                                _on_tap(events, parking)
                            pressed_at = None
            except Exception as exc:  # noqa: BLE001  relay restarting or not up yet: retry, but say so once
                if repr(exc) != last_error:
                    logger.warning("episode buttons: relay connection failed (%r), retrying", exc)
                    last_error = repr(exc)
                await asyncio.sleep(1.0)

    threading.Thread(
        target=lambda: asyncio.run(watch()), name="lego-box-buttons", daemon=True
    ).start()


record_so101.start_vr_episode_buttons = start_episode_buttons

# --- unpark at the start of each recorded episode ------------------------------------------
# record() calls record_loop with a dataset only while recording an episode, so that call is the
# episode start, however it was started (B or the keyboard). The kit's start gate wraps this later
# and runs its READY phase without a dataset, so READY never unparks. If the episode ends before
# the ramp was picked up (no fresh xr_frames), the request is dropped.

lerobot_record = record_so101.lerobot_record
_tracked_record_loop = lerobot_record.record_loop  # _recording.py's wrapper


def _record_loop(*args, **kwargs):
    unpark = UNPARK_Q is not None and kwargs.get("dataset") is not None
    if unpark:
        logger.info("episode start → unparking (recorded)")
        ramp["target"] = UNPARK_Q
    try:
        return _tracked_record_loop(*args, **kwargs)
    finally:
        if unpark and ramp["target"] is UNPARK_Q:
            ramp["target"] = None


lerobot_record.record_loop = _record_loop

# --- our controls banner, printed after the kit's (which describes its B/Y scheme) ----------

_orig_record = lerobot_record.record


def _record(cfg):
    print(CONTROLS.format(unpark=UNPARK_CONTROLS if UNPARK_Q is not None else ""), flush=True)
    phase["ready_hint"] = "tap B to record  ·  hold B to end the session"
    return _orig_record(cfg)


lerobot_record.record = _record

if __name__ == "__main__":
    sys.argv[0] = str(KIT_EXAMPLES / "record_so101.py")
    record_so101.main()
