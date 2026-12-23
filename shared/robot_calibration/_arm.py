"""The follower arm, for the tools that move it.

Every goal goes through Arm.command, which refuses anything but a small step inside the servo limits.
Arm.hold freezes the arm where it is, with torque on, and after that nothing can move it again
through this object. All values are raw ticks in MOTORS order: the five arm joints, then the gripper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from _lerobot_io import (
    DEG_PER_TICK,
    MA_PER_CURRENT_COUNT,
    MOTORS,
    differences,
    raw_bus,
    read_registers,
)

GUARD_TICKS = 23  # goals stay 2 degrees inside the servo's own limits
MAX_STEP_TICKS = 30  # 2.6 degrees: the most a goal may change from one command to the next
# (200 deg/s is 23 ticks per 10 ms)
FOLLOWER_P_COEFFICIENT = 16  # what LeRobot's follower setup leaves in the servos


class ArmError(RuntimeError):
    pass


@dataclass
class Reading:
    ticks: np.ndarray  # (6,) Present_Position
    current_ma: np.ndarray  # (6,) size of the motor current
    load: np.ndarray  # (6,) signed drive, in 0.1 % of full: its sign is the direction of the torque


def _signed(value: int, sign_bit: int) -> int:
    """Sign-magnitude registers come decoded or not, depending on the bus: accept both."""
    return -(value - (1 << sign_bit)) if value >= (1 << sign_bit) else value


class Arm:
    def __init__(self, bus, calibration: dict, owner=None):
        self.bus = bus
        self._owner = owner  # the LeRobot robot object the bus belongs to, when there is one
        self.low = np.array([calibration[m].range_min for m in MOTORS], float)
        self.high = np.array([calibration[m].range_max for m in MOTORS], float)
        self.goal: np.ndarray | None = None  # the last goal the servos were given
        self.stopped: str | None = None  # why the arm was frozen, once it has been

    # -- reading

    def _read(self, name: str) -> dict:
        error = None
        for _ in range(3):
            try:
                return self.bus.sync_read(name, normalize=False)
            except Exception as e:  # noqa: BLE001 (a lost packet: try again, then give up loudly)
                error = e
        raise ArmError(f"the servos stopped answering ({name}): {error}")

    def read(self) -> Reading:
        ticks, current, load = (
            self._read("Present_Position"),
            self._read("Present_Current"),
            self._read("Present_Load"),
        )
        return Reading(
            ticks=np.array([ticks[m] for m in MOTORS], float),
            current_ma=np.array([abs(_signed(int(current[m]), 15)) for m in MOTORS], float)
            * MA_PER_CURRENT_COUNT,
            load=np.array([_signed(int(load[m]), 10) for m in MOTORS], float),
        )

    def health(self) -> dict:
        return {
            name: self._read(name) for name in ("Present_Voltage", "Present_Temperature", "Status")
        }

    # -- moving

    def start(self) -> Reading:
        """Take over an arm whose torque is on: its present goal becomes ours."""
        torque = self._read("Torque_Enable")
        if not all(torque[m] for m in MOTORS):
            raise ArmError(
                "torque is not on for every motor: " + ", ".join(m for m in MOTORS if not torque[m])
            )
        goal = self._read("Goal_Position")
        self.goal = np.array([goal[m] for m in MOTORS], float)
        reading = self.read()
        apart = np.abs(self.goal - reading.ticks) * DEG_PER_TICK
        if apart.max() > 8:
            worst = MOTORS[int(apart.argmax())]
            raise ArmError(
                f"{worst} is {apart.max():.0f}° away from its goal: not taking over an arm in that state"
            )
        return reading

    def command(self, goal) -> None:
        """Give the servos a new goal. The one way to move the arm."""
        if self.stopped is not None:
            raise ArmError(f"the arm was stopped ({self.stopped}); it will not be moved again")
        if self.goal is None:
            raise ArmError("start() the arm before commanding it")
        goal = np.rint(np.asarray(goal, float))
        low, high = self.low + GUARD_TICKS, self.high - GUARD_TICKS
        # At rest the arm may sit closer to a limit than the guard allows (folded on its end stops).
        # From there a goal may come inwards, never go further out.
        beyond = np.abs(goal - np.clip(goal, low, high))
        was_beyond = np.abs(self.goal - np.clip(self.goal, low, high))
        if np.any(beyond > was_beyond):
            worst = MOTORS[int((beyond - was_beyond).argmax())]
            raise ArmError(
                f"goal for {worst} is outside its limits (asked {goal[MOTORS.index(worst)]:.0f})"
            )
        step = np.abs(goal - self.goal)
        if step.max() > MAX_STEP_TICKS:
            worst = MOTORS[int(step.argmax())]
            raise ArmError(
                f"goal for {worst} jumps by {step.max():.0f} ticks; at most {MAX_STEP_TICKS} per command"
            )
        if np.any(goal != self.goal):
            self.bus.sync_write(
                "Goal_Position", {m: int(g) for m, g in zip(MOTORS, goal)}, normalize=False
            )
        self.goal = goal

    def hold(self, why: str) -> None:
        """Freeze: every servo's goal becomes where it is now, so nothing pushes any more. Torque
        stays on, so the arm does not fall. Safe to call more than once."""
        if self.stopped is None:
            self.stopped = why or "stopped"
        for _ in range(2):
            try:
                ticks = self.bus.sync_read("Present_Position", normalize=False)
                self.bus.sync_write(
                    "Goal_Position", {m: int(ticks[m]) for m in MOTORS}, normalize=False
                )
                self.goal = np.array([ticks[m] for m in MOTORS], float)
                return
            except Exception:  # noqa: BLE001, S112 (this is the last line of defence: try once more)
                continue

    def release(self) -> None:
        """Torque off: the arm goes limp where it is."""
        self.stopped = self.stopped or "released"
        self.bus.disable_torque()

    def close(self) -> None:
        """Let go of the serial port, leaving the torque as it is."""
        if self._owner is not None:
            self._owner.disconnect()  # configured not to touch the torque
        else:
            self.bus.disconnect(disable_torque=False)


# ---- the real arm


def look(cfg, calibration: dict) -> dict:
    """What state the follower is in, without changing anything."""
    names = [
        "Present_Position",
        "Goal_Position",
        "Torque_Enable",
        "P_Coefficient",
        "Operating_Mode",
        "Present_Voltage",
        "Present_Temperature",
        "Status",
    ]
    with raw_bus(cfg.robot_port) as bus:
        registers = read_registers(bus, names)
        in_motors = bus.read_calibration()
    missing = [n for n in names[:3] + names[5:7] if n not in registers]
    if missing:
        raise ArmError(f"could not read {', '.join(missing)} from the follower")
    found = differences(calibration, in_motors)
    if found:
        raise ArmError(
            f"{cfg.calibration_file} does not match what the servos hold ({'; '.join(found)}). "
            "Run probe.py to see both; nothing is moved until they agree."
        )
    return {
        "ticks": np.array([registers["Present_Position"][m] for m in MOTORS], float),
        "torque": np.array([registers["Torque_Enable"][m] for m in MOTORS], bool),
        "volts": np.array([registers["Present_Voltage"][m] for m in MOTORS], float) / 10,
        "temperature": np.array([registers["Present_Temperature"][m] for m in MOTORS], float),
        "p_gain": [registers.get("P_Coefficient", {}).get(m) for m in MOTORS],
        "mode": [registers.get("Operating_Mode", {}).get(m) for m in MOTORS],
    }


def open_arm(cfg, calibration: dict, state: dict | None = None) -> Arm:
    """Connect to the follower and leave it holding its present pose.

    Torque off (the normal start): goals are first set to the present positions, then LeRobot's own
    follower setup runs (same gains as during recording) and switches torque on, so the arm simply
    locks where it lies. LeRobot's interactive calibration is never entered.
    Torque already on (after a stop): the arm is taken over as it is. LeRobot's setup is NOT run,
    because it switches torque off while it writes its settings and the arm would drop.
    """
    state = state or look(cfg, calibration)
    if state["torque"].all():
        if set(state["p_gain"]) != {FOLLOWER_P_COEFFICIENT} or set(state["mode"]) != {0}:
            raise ArmError(
                "the arm is holding, but not with LeRobot's follower settings. Support it by hand and "
                "run park.py --release, then start again."
            )
        from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

        bus = SerialMotorsBus(
            cfg.robot_port,
            {m: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, m in enumerate(MOTORS)},
        )
        bus.connect()
        arm = Arm(bus, calibration)
    elif state["torque"].any():
        raise ArmError(
            "torque is on for some motors only. Support the arm and run park.py --release."
        )
    else:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        with raw_bus(
            cfg.robot_port
        ) as bus:  # a stale goal is what an arm jumps to when torque comes on
            reads = [bus.sync_read("Present_Position", normalize=False) for _ in range(3)]
            goal = {m: int(sorted(r[m] for r in reads)[1]) for m in MOTORS}
            bus.sync_write("Goal_Position", goal, normalize=False)
        follower = SO101Follower(
            SO101FollowerConfig(
                port=cfg.robot_port,
                id=cfg.robot_id,
                use_degrees=True,
                calibration_dir=cfg.calibration_file.parent,
                disable_torque_on_disconnect=False,  # an error must leave the arm holding, not falling
            )
        )
        follower.connect(calibrate=False)
        arm = Arm(follower.bus, calibration, owner=follower)
    try:
        arm.start()
    except Exception:
        arm.hold("could not take over the arm")
        arm.close()
        raise
    return arm


def rest_ticks(
    calibration: dict, ticks: np.ndarray, back_off_deg: float = 3.0, gripper_open: float = 0.9
) -> np.ndarray:
    """Where to leave the arm: the given (folded) pose, moved off any end stop it leans on, with
    the gripper open."""
    low = np.array([calibration[m].range_min for m in MOTORS], float)
    high = np.array([calibration[m].range_max for m in MOTORS], float)
    back_off = back_off_deg / DEG_PER_TICK
    rest = np.clip(np.asarray(ticks, float), low + back_off, high - back_off)
    rest[5] = low[5] + gripper_open * (high[5] - low[5])
    return np.rint(rest)


def is_folded(calibration: dict, ticks: np.ndarray, within_deg: float = 12.0) -> bool:
    """Whether the arm lies in its rest pose: upper arm back and forearm folded onto it."""
    lift, elbow = calibration["shoulder_lift"], calibration["elbow_flex"]
    lift_from_stop = (ticks[1] - lift.range_min) * DEG_PER_TICK
    elbow_from_stop = (elbow.range_max - ticks[2]) * DEG_PER_TICK
    return lift_from_stop < within_deg and elbow_from_stop < within_deg
