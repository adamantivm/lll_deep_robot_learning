"""Run vr-teleop-kit's record_so101.py with lego_box's settings. Started by record.py, not by hand.

Parts of the kit recorder are replaced before calling its main(), so the kit itself stays unmodified:
- cameras: common.camera_configs() for the config in LEGO_BOX_CONFIG (USB format, V4L2 backend);
- teleop: xr_frame_stale_timeout_s from LEGO_BOX_STALE_TIMEOUT_S, if set;
- episode buttons: the kit's watcher connects to the wss:// relay without an SSL context, so with
  the relay's self-signed certificate it never connects and B/Y do nothing. It is replaced by one
  that accepts the certificate and needs only the B button of the hand driving the arm
  (see CONTROLS);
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT_EXAMPLES = HERE.parent / "vr_teleop" / "vr-teleop-kit" / "examples"
sys.path.insert(0, str(HERE))
from common import camera_configs, load_config  # noqa: E402

sys.path.insert(0, str(KIT_EXAMPLES))  # record_so101 imports teleop_so101 from its own folder
import record_so101  # noqa: E402
import websockets  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.keyboard_input import apply_recording_control  # noqa: E402

logger = logging.getLogger("lego_box")

HOLD_S = 1.0  # B held at least this long is a "hold", shorter is a "tap"
B_BUTTON_INDEX = record_so101.EPISODE_BUTTON_INDEX  # B on the right controller, Y on the left

CONTROLS = """
──────────── lego_box recording controls ────────────
  Only the B button of the controller driving the arm (Y if you drive with the left hand).
  READY      teleop is live, nothing is saved
             tap B   → start recording
             hold B  → end the session (1 s)
  RECORDING  tap B   → end the episode and SAVE it
             hold B  → DISCARD the episode and go back to READY (1 s)
  Keyboard (terminal): → save · ← discard · Esc end the session (saves a recording episode)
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

phase = {"recording": False}
lerobot_record = record_so101.lerobot_record
_orig_record_loop = lerobot_record.record_loop


def _tracked_record_loop(*args, **kwargs):
    phase["recording"] = kwargs.get("dataset") is not None
    try:
        return _orig_record_loop(*args, **kwargs)
    finally:
        phase["recording"] = False


lerobot_record.record_loop = _tracked_record_loop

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


def _on_tap(events: dict) -> None:
    if phase["recording"]:
        logger.info("B tap → end and save the episode")
    else:
        logger.info("B tap → start recording")
    events["exit_early"] = True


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
                                _on_tap(events)
                            pressed_at = None
            except Exception as exc:  # relay restarting or not up yet: retry, but say so once
                if repr(exc) != last_error:
                    logger.warning("episode buttons: relay connection failed (%r), retrying", exc)
                    last_error = repr(exc)
                await asyncio.sleep(1.0)

    threading.Thread(target=lambda: asyncio.run(watch()), name="lego-box-buttons", daemon=True).start()


record_so101.start_vr_episode_buttons = start_episode_buttons

# --- skip saving an empty episode -----------------------------------------------------------
# Ending the session from READY leaves record() calling save_episode() with no frames.

_orig_save_episode = LeRobotDataset.save_episode


def _save_episode(self, episode_data=None, *args, **kwargs):
    if episode_data is None and not self.has_pending_frames():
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
