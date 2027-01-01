"""LeRobot calibration files and what the servos themselves hold.

A LeRobot calibration is, per motor: id, drive_mode, homing_offset, range_min, range_max. The servo
applies the homing offset itself (Present_Position = encoder - homing_offset) and refuses goals
outside [range_min, range_max]; LeRobot turns ticks into degrees around the middle of that range:

    degrees = (ticks - (range_min + range_max) / 2) * 360 / 4095

So the file can only say "zero is halfway between the limits". Everything here works in raw ticks.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

MOTORS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
ARM_JOINTS = MOTORS[:5]
TICKS_PER_TURN = 4096
# LeRobot divides by resolution - 1, so its degrees are 0.024 % larger than true degrees.
LEROBOT_DEG_PER_TICK = 360 / (TICKS_PER_TURN - 1)
DEG_PER_TICK = 360 / TICKS_PER_TURN
# Present_Current counts are 6.5 mA each (Feetech STS memory table).
MA_PER_CURRENT_COUNT = 6.5


@contextmanager
def raw_bus(port: str):
    """A bus that reads and writes raw ticks and has no calibration to apply.

    Opening it only reads model numbers and firmware versions. Closing it leaves the torque exactly
    as it was: LeRobot's default would switch every motor off, dropping an arm that is holding.
    """
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    bus = SerialMotorsBus(
        port,
        {name: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, name in enumerate(MOTORS)},
    )
    bus.connect()
    try:
        yield bus
    finally:
        bus.disconnect(disable_torque=False)


def read_registers(bus, names: list[str]) -> dict[str, dict[str, int]]:
    """{register: {motor: raw value}}, a failed read left out."""
    values = {}
    for name in names:
        try:
            values[name] = {m: int(v) for m, v in bus.sync_read(name, normalize=False).items()}
        except Exception:  # noqa: BLE001, S112 (a register this firmware lacks, or a lost packet)
            continue
    return values


def load_calibration(path: Path) -> dict:
    """A LeRobot calibration file, as {motor: MotorCalibration}."""
    import draccus
    from lerobot.motors import MotorCalibration

    with open(path) as f, draccus.config_type("json"):
        return draccus.load(dict[str, MotorCalibration], f)


def save_calibration(path: Path, calibration: dict) -> None:
    """Written the way LeRobot writes it (see lerobot.robots.robot.Robot._save_calibration)."""
    import draccus

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f, draccus.config_type("json"):
        draccus.dump(calibration, f, indent=4)


def differences(file_calibration: dict, motor_calibration: dict) -> list[str]:
    """What LeRobot's is_calibrated would object to: homing offset and limits, per motor."""
    found = []
    for motor in MOTORS:
        a, b = file_calibration.get(motor), motor_calibration.get(motor)
        if a is None or b is None:
            found.append(f"{motor}: missing from the {'file' if a is None else 'motors'}")
            continue
        for field in ("homing_offset", "range_min", "range_max"):
            if getattr(a, field) != getattr(b, field):
                found.append(
                    f"{motor}.{field}: file {getattr(a, field)}, motor {getattr(b, field)}"
                )
    return found


def middle_ticks(calibration: dict) -> dict[str, float]:
    """The tick LeRobot calls 0 degrees, per motor."""
    return {m: (c.range_min + c.range_max) / 2 for m, c in calibration.items()}


def lerobot_degrees(calibration: dict, ticks: dict[str, float]) -> dict[str, float]:
    """Ticks as LeRobot reports them with use_degrees=True (the gripper as 0..100)."""
    middle = middle_ticks(calibration)
    out = {}
    for motor, tick in ticks.items():
        c = calibration[motor]
        if motor == "gripper":
            out[motor] = (
                (min(c.range_max, max(c.range_min, tick)) - c.range_min)
                / (c.range_max - c.range_min)
                * 100
            )
        else:
            out[motor] = (tick - middle[motor]) * LEROBOT_DEG_PER_TICK
    return out


# ---- a LeRobot file that says what the calibration found


def candidate(calibration: dict, zero_ticks: dict[str, float], limits: str = "shrink") -> dict:
    """A copy of a LeRobot calibration whose range midpoints are the given zero ticks.

    LeRobot can only place zero halfway between the limits, and the limits are what the servo
    enforces, so moving the zero means moving a limit:
      "shrink": pull one limit in. Never leaves the old range; costs travel on that side.
      "extend": push one limit out. Keeps all travel; that limit then lies beyond what was recorded
                as the joint's end stop, so the servo will no longer refuse goals there.
    Homing offsets are left alone, so ticks keep their meaning. Motors without an entry in
    zero_ticks (the gripper) are copied unchanged.
    """
    from lerobot.motors import MotorCalibration

    if limits not in ("shrink", "extend"):
        raise ValueError(f"limits must be 'shrink' or 'extend', not {limits!r}")
    out = {}
    for motor, old in calibration.items():
        low, high = old.range_min, old.range_max
        if motor in zero_ticks:
            total = round(2 * float(zero_ticks[motor]))  # low + high; the zero may be a half tick
            pick = max if limits == "shrink" else min
            low = pick(old.range_min, total - old.range_max)
            high = total - low
            if not (0 <= low < high <= TICKS_PER_TURN - 1):
                raise ValueError(
                    f"{motor}: a range centred on tick {total / 2:g} would be {low}..{high}, "
                    f"outside 0..{TICKS_PER_TURN - 1}"
                )
        out[motor] = MotorCalibration(
            id=old.id,
            drive_mode=old.drive_mode,
            homing_offset=old.homing_offset,
            range_min=low,
            range_max=high,
        )
    return out


def impact(
    old: dict, new: dict, rest_pose: dict[str, float] | None = None, margin_deg: float = 3.0
) -> list[dict]:
    """What replacing `old` by `new` changes, per arm joint.

    shift_deg: how much higher the same physical pose reads in LeRobot degrees afterwards.
    lost_low_deg / lost_high_deg: travel the servo will newly refuse at each end.
    past_low_deg / past_high_deg: how far a new limit lies beyond the old one.
    rest: whether the shared rest pose (the same numbers, read with the new file) still lies inside
    the new limits and at least margin_deg inside the old ones, which were the recorded end stops.
    """
    rows = []
    for joint in ARM_JOINTS:
        a, b = old[joint], new[joint]
        middle_old, middle_new = (a.range_min + a.range_max) / 2, (b.range_min + b.range_max) / 2
        row = {
            "joint": joint,
            "old": (a.range_min, a.range_max),
            "new": (b.range_min, b.range_max),
            "shift_deg": (middle_old - middle_new) * LEROBOT_DEG_PER_TICK,
            "lost_low_deg": max(0, b.range_min - a.range_min) * DEG_PER_TICK,
            "lost_high_deg": max(0, a.range_max - b.range_max) * DEG_PER_TICK,
            "past_low_deg": max(0, a.range_min - b.range_min) * DEG_PER_TICK,
            "past_high_deg": max(0, b.range_max - a.range_max) * DEG_PER_TICK,
        }
        if rest_pose is not None:
            degrees = rest_pose.get(joint, rest_pose.get(f"{joint}.pos"))
            tick = degrees / LEROBOT_DEG_PER_TICK + middle_new
            margin = margin_deg / DEG_PER_TICK
            if not b.range_min <= tick <= b.range_max:
                beyond = max(b.range_min - tick, tick - b.range_max) * DEG_PER_TICK
                row["rest"] = f"{degrees:g}° is {beyond:.1f}° outside the new limits"
            elif not a.range_min + margin <= tick <= a.range_max - margin:
                room = min(tick - a.range_min, a.range_max - tick) * DEG_PER_TICK
                if room < 0:
                    row["rest"] = f"{degrees:g}° is {-room:.1f}° BEYOND the recorded end stop"
                else:
                    row["rest"] = f"{degrees:g}° is only {room:.1f}° from the recorded end stop"
            else:
                row["rest"] = "ok"
        rows.append(row)
    return rows


def format_impact(rows: list[dict]) -> str:
    lines = [
        f"  {'joint':14} {'limits (ticks)':>24}  {'reads':>8}  {'travel lost':>12}  {'past old limit':>14}  rest pose"
    ]
    for r in rows:
        lost = max(r["lost_low_deg"], r["lost_high_deg"])
        side = "low" if r["lost_low_deg"] > r["lost_high_deg"] else "high"
        past = max(r["past_low_deg"], r["past_high_deg"])
        past_side = "low" if r["past_low_deg"] > r["past_high_deg"] else "high"
        change = (
            f"{r['old'][0]}..{r['old'][1]} -> {r['new'][0]}..{r['new'][1]}"
            if r["old"] != r["new"]
            else f"{r['old'][0]}..{r['old'][1]} (same)"
        )
        lines.append(
            f"  {r['joint']:14} {change:>24}  {r['shift_deg']:+7.2f}°  "
            + (f"{lost:6.1f}° {side:4}" if lost else f"{'-':>12}")
            + "  "
            + (f"{past:8.1f}° {past_side:4}" if past else f"{'-':>14}")
            + f"  {r.get('rest', '')}"
        )
    return "\n".join(lines)


def write_to_motors(port: str, calibration: dict) -> None:
    """Store a calibration in the servos (homing offset and limits) and read it back.

    Refuses while any motor has torque on: these are EEPROM registers, the servo only accepts them
    with torque off, and a limit that moves under a holding arm is not something to find out about.
    """
    with raw_bus(port) as bus:
        torque = bus.sync_read("Torque_Enable", normalize=False)
        if any(torque.values()):
            raise RuntimeError(
                "torque is on for "
                + ", ".join(m for m, v in torque.items() if v)
                + ": park the arm first"
            )
        bus.disable_torque()  # already off; this is what unlocks the EEPROM for writing
        bus.write_calibration(calibration, cache=False)
        found = differences(calibration, bus.read_calibration())
        if found:
            raise RuntimeError("the servos did not take the calibration: " + "; ".join(found))
        # A goal left over from before would be the first thing the arm moves to when torque returns.
        present = bus.sync_read("Present_Position", normalize=False)
        bus.sync_write("Goal_Position", {m: int(v) for m, v in present.items()}, normalize=False)
