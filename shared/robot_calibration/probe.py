"""Look at a setup without moving anything: ports, what the servos hold, cameras, target detection.

    python shared/robot_calibration/probe.py --setup <your setup>
    python shared/robot_calibration/probe.py --setup <your setup> --write-calibration-from-eeprom

Read-only towards the motors: it never enables or disables torque, never writes a register and never
sends a goal, so it is safe to run at any time, also while the arm is holding a pose.

--write-calibration-from-eeprom saves the calibration stored in the servos as a LeRobot calibration
file, for an arm that was calibrated elsewhere (it never replaces an existing file).
Camera snapshots go to outputs/robot_calibration/<setup>/probe/.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _board import Board, Detector, load_spec
from _cameras import Camera, draw_detection
from _lerobot_io import (
    MA_PER_CURRENT_COUNT,
    MOTORS,
    differences,
    lerobot_degrees,
    load_calibration,
    raw_bus,
    read_registers,
    save_calibration,
)
from _session import DEFAULT_BOARD, relative, setup_outputs

sys.path.insert(0, str(HERE.parent / "lego_box"))
from common import ConfigError, config_arg_parser, load_config

REGISTERS = [
    "Present_Position",
    "Goal_Position",
    "Torque_Enable",
    "Homing_Offset",
    "Min_Position_Limit",
    "Max_Position_Limit",
    "P_Coefficient",
    "Max_Torque_Limit",
    "Torque_Limit",
    "Present_Current",
    "Present_Load",
    "Present_Voltage",
    "Present_Temperature",
    "Status",
]
FOLLOWER_P_COEFFICIENT = 16  # LeRobot's follower setup writes this; a leader keeps the factory 32

results: list[tuple[str, str, str]] = []
folded_follower: list[bool] = []  # set by probe_arm: whether the follower lies folded at rest


def report(status: str, check: str, detail: str = "") -> None:
    results.append((status, check, detail))
    print(f"[{status:4}] {check}" + (f": {detail}" if detail else ""), flush=True)


def probe_arm(label: str, port: str, calibration_file: Path, write: bool, follower: bool) -> None:
    if not Path(port).exists():
        report("FAIL", f"{label} port", f"{port} does not exist (plugged in and powered?)")
        return
    try:
        with raw_bus(port) as bus:
            registers = read_registers(bus, REGISTERS)
            in_motors = bus.read_calibration()
    except Exception as e:  # noqa: BLE001 (any bus failure is reported the same way)
        report("FAIL", f"{label} bus", f"{port}: {type(e).__name__}: {str(e).strip()[:200]}")
        return
    report("OK", f"{label} bus", f"{port} -> {Path(port).resolve()}, 6 motors answer")

    print(f"       {'':20}" + "".join(f"{m:>15}" for m in MOTORS))
    for name in REGISTERS:
        if name in registers:
            print(f"       {name:20}" + "".join(f"{registers[name][m]:>15}" for m in MOTORS))

    volts = [v / 10 for v in registers.get("Present_Voltage", {}).values()]
    hottest = max(registers.get("Present_Temperature", {}).values(), default=0)
    torque_on = [m for m, v in registers.get("Torque_Enable", {}).items() if v]
    peak_ma = max((abs(v) for v in registers.get("Present_Current", {}).values()), default=0)
    state = (
        f"{min(volts):.1f}-{max(volts):.1f} V, hottest motor {hottest} °C, "
        f"torque {'ON for ' + ', '.join(torque_on) if torque_on else 'off'}, "
        f"peak current {peak_ma * MA_PER_CURRENT_COUNT:.0f} mA"
    )
    report("WARN" if hottest > 55 else "OK", f"{label} state", state)

    gains = set(registers.get("P_Coefficient", {}).values())
    if follower and gains != {FOLLOWER_P_COEFFICIENT}:
        report(
            "WARN",
            f"{label} identity",
            f"P gain {sorted(gains)}, not LeRobot's follower value {FOLLOWER_P_COEFFICIENT}: "
            "is this port really the follower? (a follower LeRobot never connected also reads 32)",
        )
    elif not follower and gains == {FOLLOWER_P_COEFFICIENT}:
        report(
            "WARN",
            f"{label} identity",
            "carries LeRobot's follower settings: are the ports swapped?",
        )
    else:
        report("OK", f"{label} identity", f"P gain {sorted(gains)}, as expected")

    untouched = all(
        c.homing_offset == 0 and c.range_min == 0 and c.range_max >= 4095
        for c in in_motors.values()
    )
    if untouched:
        report(
            "FAIL", f"{label} calibration", "the servos hold no calibration: run lerobot-calibrate"
        )
        return
    if calibration_file.is_file():
        found = differences(load_calibration(calibration_file), in_motors)
        if found:
            report(
                "FAIL",
                f"{label} calibration",
                f"{relative(calibration_file)} differs from the servos: " + "; ".join(found),
            )
        else:
            report("OK", f"{label} calibration", f"{relative(calibration_file)} matches the servos")
    elif write:
        save_calibration(calibration_file, in_motors)
        report(
            "OK",
            f"{label} calibration",
            f"read from the servos, saved to {relative(calibration_file)}",
        )
    else:
        report(
            "WARN",
            f"{label} calibration",
            f"{relative(calibration_file)} not found; --write-calibration-from-eeprom creates it "
            "from what the servos hold",
        )

    present = registers.get("Present_Position")
    if present:
        degrees = lerobot_degrees(in_motors, present)
        pose = ", ".join(f"{m} {degrees[m]:.1f}" for m in MOTORS)
        at_limit = [
            m
            for m in MOTORS
            if min(present[m] - in_motors[m].range_min, in_motors[m].range_max - present[m]) < 25
        ]
        note = f" (within 2° of a limit: {', '.join(at_limit)})" if at_limit else ""
        report("OK", f"{label} pose", f"LeRobot degrees, gripper in %: {pose}{note}")
        if follower:
            from _arm import is_folded

            folded_follower.append(is_folded(in_motors, [present[m] for m in MOTORS]))


def probe_camera(cfg, name: str, detector: Detector, folder: Path) -> None:
    import cv2
    import numpy as np

    device = cfg.cameras[name]
    if not Path(device).exists():
        report("FAIL", f"camera {name}", f"{device} does not exist (see ls /dev/v4l/by-id)")
        return
    try:
        with Camera(cfg, name) as camera:
            fps, frame = camera.measure_fps()
            fourcc = camera.fourcc
    except Exception as e:  # noqa: BLE001 (report any camera failure the same way)
        report("FAIL", f"camera {name}", f"{device}: {type(e).__name__}: {str(e).strip()[:200]}")
        return
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = folder / f"{name}.png"
    cv2.imwrite(str(snapshot), frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    detail = (
        f"{width}x{height} {fourcc}, {fps:.1f} fps, brightness {gray.mean():.0f}/255, "
        f"snapshot {relative(snapshot)}"
    )
    report(
        "OK" if fps > 25 else "WARN",
        f"camera {name}",
        detail + ("" if fps > 25 else " (slow: dim light?)"),
    )

    detection = detector.detect(gray)
    total = len(detector.board.corner_points)
    if len(detection.marker_ids) == 0:
        if name == "wrist" and any(folded_follower):
            report("OK", f"target in {name}", "not seen, as expected: folded at rest it looks up")
        else:
            report("WARN", f"target in {name}", "not seen")
        return
    sides = np.linalg.norm(
        detection.marker_corners - np.roll(detection.marker_corners, 1, axis=1), axis=2
    )
    px_per_mm = float(np.median(sides)) / detector.board.spec.marker_mm
    overlay = folder / f"{name}_detected.png"
    cv2.imwrite(str(overlay), draw_detection(frame, detection))
    report(
        "OK" if len(detection) >= 6 else "WARN",
        f"target in {name}",
        f"{len(detection)}/{total} corners, {len(detection.marker_ids)} markers, "
        f"{px_per_mm:.2f} px/mm ({px_per_mm * detector.board.spec.marker_mm / 6:.1f} px per marker cell), "
        f"overlay {relative(overlay)}",
    )


def main() -> int:
    parser = config_arg_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--write-calibration-from-eeprom",
        action="store_true",
        help="save the calibration the servos hold as a LeRobot file, where that file is missing",
    )
    parser.add_argument(
        "--board", type=Path, default=DEFAULT_BOARD, help="target description (JSON)"
    )
    parser.add_argument("--no-cameras", action="store_true", help="skip the cameras")
    args = parser.parse_args()
    try:
        cfg = load_config(args.setup)
    except ConfigError as e:
        report("FAIL", "config", str(e))
        return 1
    report("OK", "config", f"{relative(cfg.path)} (setup {cfg.setup!r}, teleop {cfg.teleop})")

    write = args.write_calibration_from_eeprom
    probe_arm("follower", cfg.robot_port, cfg.calibration_file, write, follower=True)
    if cfg.teleop == "leader":
        probe_arm("leader", cfg.leader_port, cfg.leader_calibration_file, write, follower=False)

    if not args.no_cameras:
        detector = Detector(Board(load_spec(args.board)))
        for name in cfg.cameras:
            probe_camera(cfg, name, detector, setup_outputs(cfg) / "probe")

    counts = {s: sum(r[0] == s for r in results) for s in ("OK", "WARN", "FAIL")}
    print(f"\n{counts['OK']} ok, {counts['WARN']} warnings, {counts['FAIL']} failures")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
