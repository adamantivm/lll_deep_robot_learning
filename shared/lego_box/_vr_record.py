"""Run vr-teleop-kit's record_so101.py with lego_box's settings. Started by record.py, not by hand.

Parts of the kit recorder are replaced before calling its main(), so the kit itself stays unmodified:
- cameras: common.camera_configs() for the config in LEGO_BOX_CONFIG (USB format, V4L2 backend);
- teleop: xr_frame_stale_timeout_s from LEGO_BOX_STALE_TIMEOUT_S, if set;
- episode buttons: the kit's watcher connects to the wss:// relay without an SSL context, so with
  the relay's self-signed certificate it never connects and B/Y do nothing. It is replaced by one
  that accepts the certificate and needs only the B button of the hand driving the arm
  (see CONTROLS);
- return to rest: tapping B while recording first ramps the arm to the rest pose (the teleop's own
  "go home" ramp, so it is recorded as normal actions), then saves the episode. Discarding returns
  to rest too, DISCARD_REST_DELAY_S later. The rest pose comes from SO101_REST_POSE, set by
  record.py from common.REST_POSE;
- B is ignored while an episode is being saved (wait for READY);
- IK joint limits widened to include the rest pose: the folded arm is outside the URDF limits, and
  the IK would otherwise snap it inside them (a ~10° wrist flick) the moment teleop engages.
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
from _recording import phase, record_with_viewer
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
RAMP_START_TIMEOUT_S = 1.0  # no ramp by then (no fresh xr_frames): save without returning
RAMP_SETTLE_S = 0.3  # keep recording this long at rest after the ramp ends
DISCARD_REST_DELAY_S = 3.0  # after a discard, wait this long, then return to rest
READY_WAIT_S = 30.0  # after a discard, give up returning to rest if READY doesn't come by then
IK_REST_MARGIN_RAD = np.radians(2.0)  # IK limits reach this far past the rest pose

CONTROLS = """
──────────── lego_box recording controls ────────────
  Only the B button of the controller driving the arm (Y if you drive with the left hand).
  READY      teleop is live, nothing is saved
             tap B   → start recording
             hold B  → end the session (1 s)
  RECORDING  tap B   → arm returns to rest (recorded), then the episode is SAVED
             hold B  → DISCARD the episode (1 s); 3 s later the arm returns to rest
  SAVING     B is ignored: wait for the READY banner
  Keyboard (terminal): → save · ← discard · Esc end the session (saves a recording episode)
  Rest pose: fully folded, wrist up, gripper open. Episodes start and end there.
  Still frames before the first motion are not recorded (except the last 0.3 s).
  The terminal shows READY / RECORDING / saving; the headset does not.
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

# --- IK limits include the rest pose ----------------------------------------------------------

REST_Q = np.asarray(parse_rest_pose_env("SO101_REST_POSE", DEFAULT_Q_REST.tolist()), dtype=float)
_orig_solver_init = SO101IKSolver.__init__


def _solver_init(self, *args, **kwargs):
    _orig_solver_init(self, *args, **kwargs)
    self.joint_limits[:, 0] = np.minimum(self.joint_limits[:, 0], REST_Q - IK_REST_MARGIN_RAD)
    self.joint_limits[:, 1] = np.maximum(self.joint_limits[:, 1], REST_Q + IK_REST_MARGIN_RAD)


SO101IKSolver.__init__ = _solver_init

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


async def _start_ramp(state: str):
    """Ask for the rest ramp; the teleop running it, or None if it didn't start (no fresh
    xr_frames, or the phase left `state`)."""
    ramp["requested"] = True
    deadline = time.monotonic() + RAMP_START_TIMEOUT_S
    teleop = ramp["teleop"]
    while not (teleop and teleop._arm["ramp_active"]):
        if time.monotonic() > deadline or phase["state"] != state:
            ramp["requested"] = False
            return None
        await asyncio.sleep(0.02)
        teleop = ramp["teleop"]
    return teleop


async def _return_then_save(events: dict) -> None:
    """Ramp to rest, wait for it to end, then end the episode (it is saved)."""
    teleop = await _start_ramp("recording")
    if teleop is None:
        logger.warning("return to rest did not start, saving the episode where it is")
        events["exit_early"] = True
        return
    while teleop._arm["ramp_active"] and phase["state"] == "recording":
        await asyncio.sleep(0.02)
    await asyncio.sleep(RAMP_SETTLE_S)
    if phase["state"] == "recording" and not events.get("rerecord_episode"):
        logger.info("at rest → saving the episode")
        events["exit_early"] = True


async def _rest_after_discard() -> None:
    """DISCARD_REST_DELAY_S after a discard, once READY, ramp to rest (not recorded)."""
    await asyncio.sleep(DISCARD_REST_DELAY_S)
    deadline = time.monotonic() + READY_WAIT_S
    while phase["state"] != "ready":
        if phase["state"] == "recording" or time.monotonic() > deadline:
            return  # a new episode already started, or the session is ending
        await asyncio.sleep(0.05)
    if await _start_ramp("ready") is None:
        logger.warning("return to rest did not start: click the thumbstick to park the arm")
    else:
        logger.info("returning to rest after the discard")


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
    if phase["state"] == "busy":
        logger.info("B ignored: saving the last episode, wait for READY")
    elif phase["state"] == "ready":
        logger.info("B tap → start recording")
        events["exit_early"] = True
    elif returning["task"] is None or returning["task"].done():
        logger.info("B tap → returning to rest, then saving the episode")
        returning["task"] = asyncio.get_running_loop().create_task(_return_then_save(events))
    else:
        logger.info("B tap ignored: already returning to rest")


def _on_hold(events: dict) -> None:
    if phase["state"] == "busy":
        logger.info("B ignored: saving the last episode, wait for READY")
    elif phase["state"] == "recording":
        logger.info("B hold → discard the episode; back to rest in %.0f s", DISCARD_REST_DELAY_S)
        events["rerecord_episode"] = True
        events["exit_early"] = True
        asyncio.get_running_loop().create_task(_rest_after_discard())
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
                                _on_tap(events, returning)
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

# --- our controls banner, printed after the kit's (which describes its B/Y scheme) ----------

lerobot_record = record_so101.lerobot_record
_orig_record = lerobot_record.record


def _record(cfg):
    print(CONTROLS, flush=True)
    phase["ready_hint"] = "tap B to record  ·  hold B to end the session"
    return record_with_viewer(_orig_record, cfg)


lerobot_record.record = _record

if __name__ == "__main__":
    sys.argv[0] = str(KIT_EXAMPLES / "record_so101.py")
    record_so101.main()
