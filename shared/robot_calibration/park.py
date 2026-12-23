"""Bring the follower back to its rest pose after a stop, or let it go limp.

MOVES THE ARM (unless --release). Run it yourself, in a terminal, with the arm in view:

    python shared/robot_calibration/park.py --setup <your setup>            # go home slowly, then torque off
    python shared/robot_calibration/park.py --setup <your setup> --release  # torque off right here: HOLD THE ARM

Going home is checked against the model first, with what the last collect.py run had learned about
the arm; if no safe way can be shown the arm is left holding and --release is the way out.
ANY KEY (or Ctrl-C) freezes the arm, and the collision checks of collect.py apply here too.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _arm import ArmError, is_folded, look, open_arm
from _board import Board, BoardSpec
from _lerobot_io import load_calibration, raw_bus
from _monitor import Monitor, MonitorSettings, Stop, StopKey
from _planner import first_pass, sheet_pose
from _routine import Estimate, default_rest, go_home, to_ticks
from _session import latest_session, relative
from kinematics import Kinematics

sys.path.insert(0, str(HERE.parent / "lego_box"))
from common import ConfigError, config_arg_parser, load_config


def say(text: str) -> None:
    print(text, flush=True)


def what_is_known(cfg, calibration, session_folder: Path | None):
    """The latest belief about the arm: from the last session when it has one, else from the setup."""
    board = Board()
    kinematics = Kinematics.for_setup(cfg)
    estimate = Estimate(kinematics, sheet_pose(board), 2.5 if kinematics.calibrated else 12.0)
    hub = rest = trail = None
    folder = session_folder or latest_session(cfg)
    if folder is not None and (folder / "session.json").is_file():
        meta = json.loads((folder / "session.json").read_text())
        if "estimate" in meta:
            board = Board(BoardSpec.from_json(meta["board"]))
            estimate = Estimate.from_json(meta["estimate"])
            hub, rest, trail = meta.get("hub_ticks"), meta.get("rest_ticks"), meta.get("trail")
            say(f"using what {relative(folder)} had learned (zeros within {estimate.error_deg:g}°)")
    return board, estimate, hub, rest, trail


def main() -> int:
    parser = config_arg_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--release", action="store_true", help="switch torque off where the arm is (hold it!)"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=6.0,
        help="top speed of the fastest joint, deg/s (2-200; default 6)",
    )
    parser.add_argument(
        "--session",
        type=Path,
        help="session whose knowledge of the arm to use (default: the latest)",
    )
    parser.add_argument("--current-limit-scale", type=float, default=1.0)
    parser.add_argument("--keep-torque", action="store_true", help="leave torque on at rest")
    args = parser.parse_args()
    if not 2.0 <= args.speed <= 200.0:
        parser.error("--speed must be between 2 and 200 deg/s")
    try:
        cfg = load_config(args.setup)
        calibration = load_calibration(cfg.calibration_file)
        state = look(cfg, calibration)
    except (ConfigError, ArmError, OSError) as e:
        say(f"{type(e).__name__}: {e}")
        return 1
    if not state["torque"].any():
        say("torque is already off: the arm is limp, nothing to do")
        return 0
    if not args.release and is_folded(calibration, state["ticks"], within_deg=6.0):
        say("the arm already lies folded at rest: switching its torque off is all there is to do")
        with raw_bus(cfg.robot_port) as bus:
            bus.disable_torque()
        say("torque off")
        return 0
    if not sys.stdin.isatty():
        say("this needs a terminal: run it yourself in a devcontainer terminal")
        return 1

    if args.release:
        say("Torque will be switched OFF: the arm will fall unless you are holding it.")
        if input("Hold the arm, then type 'yes' and ENTER: ").strip().lower() != "yes":
            say("nothing done")
            return 1
        with raw_bus(cfg.robot_port) as bus:
            bus.disable_torque()
        say("torque off")
        return 0

    board, estimate, hub, rest, trail = what_is_known(cfg, calibration, args.session)
    rest = np.array(rest, float) if rest is not None else default_rest(calibration)
    if hub is None:  # no session to go by: find a roomy pose to pass through
        pose = estimate.planner(calibration, board).first_look(first_pass(estimate.error_deg))
        if pose is None:
            say("no safe pose to pass through was found. Hold the arm and use --release instead.")
            return 1
        hub = to_ticks(estimate, pose.q, state["ticks"][5])
    say(
        f"About to MOVE the follower arm '{cfg.robot_id}' home at up to {args.speed:g}°/s. ANY KEY freezes it."
    )
    if input("Type 'yes' and ENTER to start: ").strip().lower() != "yes":
        say("not started")
        return 1

    code = 0
    with StopKey() as key:
        arm = open_arm(cfg, calibration, state)
        monitor = Monitor(
            arm,
            estimate.kinematics.joint_map,
            MonitorSettings(limit_scale=args.current_limit_scale),
            key,
        )
        try:
            go_home(
                monitor,
                estimate,
                calibration,
                board,
                hub,
                rest,
                args.speed,
                min(args.speed, 6.0),
                say,
                trail,
            )
            if args.keep_torque:
                say("at rest, torque left on")
            else:
                arm.release()
                say("at rest, torque off")
        except Stop as stop:
            code = 2
            say(f"\nSTOPPED ({stop.reason}): {stop.detail}")
        except Exception:  # noqa: BLE001 (whatever it is, the arm must not be left moving)
            arm.hold("error in the script")
            code = 3
            traceback.print_exc()
        finally:
            arm.close()
    for note in monitor.messages:
        say(f"note: {note}")
    if code:
        say("The arm is holding where it stopped, torque on.")
        say(
            f"  to let it go limp: hold it, then  python shared/robot_calibration/park.py --setup {cfg.setup} --release"
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
