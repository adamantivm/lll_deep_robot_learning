"""Put a solved calibration to use. Does not move the arm; --write-eeprom writes to the servos.

    python shared/robot_calibration/apply.py <session>
        writes setups/<setup>/calibration/kinematics/<id>.json: the joint zeros, the wrist camera
        and, where the session had one, the overhead camera.
        LeRobot is not affected; kinematics.py and the calibration tools use the file from then on.

    python shared/robot_calibration/apply.py <session> --lerobot-json shrink --write-eeprom
        also replaces the setup's LeRobot calibration file by the candidate with those zeros, and
        stores its limits in the servos, so that LeRobot's degrees are the model's angles.
        THIS CHANGES WHAT JOINT VALUES MEAN: recordings and rest poses from before are off by the
        "reads" column of the report. 'shrink' loses some travel, 'extend' puts a limit past an end
        stop (see solve.py's report). The arm has to be at rest with torque off.

Commit the changed files in setups/: git history is the calibration history.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _lerobot_io import (
    differences,
    format_impact,
    impact,
    load_calibration,
    raw_bus,
    save_calibration,
    write_to_motors,
)
from _session import Session, kinematics_file, relative
from kinematics import Kinematics

sys.path.insert(0, str(HERE.parent / "lego_box"))
from common import REST_POSE, ConfigError, load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "session", type=Path, help="session folder that solve.py has written solution.json into"
    )
    parser.add_argument(
        "--setup", help="setup to write to (default: the one the session was collected on)"
    )
    parser.add_argument(
        "--lerobot-json",
        choices=("shrink", "extend"),
        help="also replace the LeRobot calibration file",
    )
    parser.add_argument(
        "--write-eeprom",
        action="store_true",
        help="also store the new limits in the servos (needs --lerobot-json)",
    )
    parser.add_argument("--yes", action="store_true", help="do not ask")
    args = parser.parse_args()
    if args.write_eeprom and not args.lerobot_json:
        parser.error("--write-eeprom needs --lerobot-json shrink|extend")
    try:
        session = Session.open(args.session)
        cfg = load_config(args.setup or session.meta["setup"])
    except (FileNotFoundError, ConfigError) as e:
        print(e)
        return 1
    solved = session.folder / "solution.json"
    if not solved.is_file():
        print(f"{relative(solved)} not found: run solve.py on the session first (without --check)")
        return 1
    kinematics = Kinematics.from_json(json.loads(solved.read_text())["kinematics"])
    calibration = load_calibration(cfg.calibration_file)
    if kinematics.homing_offsets and kinematics.homing_offsets != {
        m: c.homing_offset for m, c in calibration.items()
    }:
        print(
            f"the solution refers to other homing offsets than {relative(cfg.calibration_file)} holds: collect and solve again"
        )
        return 1

    target = kinematics_file(cfg)
    print(
        f"kinematics file: {relative(target)}{' (replaces the present one)' if target.is_file() else ''}"
    )
    new = None
    if args.lerobot_json:
        new = load_calibration(
            session.folder / "candidate" / args.lerobot_json / f"{cfg.robot_id}.json"
        )
        print(
            f"LeRobot file:    {relative(cfg.calibration_file)} is replaced ('{args.lerobot_json}'):"
        )
        print(format_impact(impact(calibration, new, REST_POSE)))
        if args.write_eeprom:
            print(
                f"servos:          homing offsets and limits of {cfg.robot_port} are rewritten to match"
            )
        else:
            print(
                "servos:          NOT written. LeRobot will notice the difference at its next connect and ask to write them."
            )
    if not args.yes and input("Type 'yes' and ENTER to go ahead: ").strip().lower() != "yes":
        print("nothing written")
        return 1

    if args.write_eeprom:
        try:
            write_to_motors(cfg.robot_port, new)
        except Exception as e:  # noqa: BLE001 (nothing has been written to files yet)
            print(f"servos not written: {type(e).__name__}: {e}")
            return 1
        print("servos written and read back")
    if new is not None:
        save_calibration(cfg.calibration_file, new)
        print(f"written: {relative(cfg.calibration_file)}")
        if not args.write_eeprom:
            try:
                with raw_bus(cfg.robot_port) as bus:
                    pending = differences(new, bus.read_calibration())
            except Exception:  # noqa: BLE001 (the arm is simply not connected)
                pending = ["could not ask them"]
            if pending:
                print("  the servos still hold the old limits: " + "; ".join(pending))
    kinematics.save(target)
    print(f"written: {relative(target)}")
    print("commit the changes in setups/ so that the calibration history stays in git")
    return 0


if __name__ == "__main__":
    sys.exit(main())
