"""Six simulated servos behind the few bus calls the tools use, for testing without an arm.

Each servo moves towards its goal at a limited speed. Its current is what holds the arm's weight
(from the same model the tools use) plus a stiff spring towards the goal, so a joint that is kept
from moving draws more and more. Time advances by one period each time positions are read.
"""

from __future__ import annotations

import numpy as np
from _lerobot_io import MA_PER_CURRENT_COUNT, MOTORS
from kinematics import JointMap, gravity_torques
from lerobot.motors import MotorCalibration

NM_PER_AMP = 1.09  # stall torque over stall current of an STS3215 at 12 V
SPRING_MA_PER_TICK = 25.0


class FakeBus:
    def __init__(
        self,
        calibration: dict,
        ticks,
        joint_map: JointMap,
        period: float = 0.01,
        torque: bool = True,
        max_speed_deg_s: float = 60.0,
    ):
        self.calibration, self.joint_map, self.period = calibration, joint_map, period
        self.present = np.array(ticks, float)
        self.goal = self.present.copy()
        self.torque = np.full(6, bool(torque))
        self.max_step = max_speed_deg_s / 360 * 4096 * period
        self.blocks: list = []  # callables(present, wanted) -> allowed positions
        self.extra_ma = np.zeros(6)  # added to the current, to fake a fault
        self.fail_reads = 0  # the next this-many reads raise
        self.misread: dict[str, int] = {}  # register -> what wrist_roll answers to its next read
        self.writes: list[tuple[str, dict]] = []
        self.time = 0.0
        self.volts, self.temperature, self.status = 119, 35, 0
        self.signed_current = False  # these servos may report the size of the current only
        self.follow_tau = 0.0  # seconds a servo trails a moving goal by (0: it keeps up exactly)
        self.sag = np.zeros(6)  # ticks each servo stands short of its goal under the arm's weight

    # -- the simulation

    def _step(self) -> None:
        self.time += self.period
        towards = self.goal - self.sag - self.present
        if self.follow_tau:  # a soft servo: it closes a share of the gap each tick
            towards = towards * min(1.0, self.period / self.follow_tau)
        wanted = self.present + np.clip(towards, -self.max_step, self.max_step)
        wanted = np.where(self.torque, wanted, self.present)
        for block in self.blocks:
            wanted = block(self.present, wanted)
        self.present = wanted

    def current_ma(self) -> np.ndarray:
        weight = np.zeros(6)
        weight[:5] = gravity_torques(self.joint_map.angles(self.present[:5])) / NM_PER_AMP * 1000
        spring = SPRING_MA_PER_TICK * (self.goal - self.present)
        return np.where(self.torque, np.clip(weight + spring + self.extra_ma, -2700, 2700), 0.0)

    # -- the bus calls

    def sync_read(self, name, motors=None, *, normalize=True, num_retry=0) -> dict:
        assert not normalize, "the tools only read raw values"
        if self.fail_reads > 0:
            self.fail_reads -= 1
            raise ConnectionError("no status packet")
        if name == "Present_Position":
            self._step()
            values = np.rint(self.present)
        elif name == "Goal_Position":
            values = self.goal
        elif name == "Torque_Enable":
            values = self.torque.astype(int)
        elif name == "Present_Current":
            current = self.current_ma() / MA_PER_CURRENT_COUNT
            values = np.rint(current if self.signed_current else np.abs(current))
        elif name == "Present_Load":
            values = np.rint(np.clip(self.current_ma() / 2.7, -1000, 1000))
        elif name == "Present_Voltage":
            values = np.full(6, self.volts)
        elif name == "Present_Temperature":
            values = np.full(6, self.temperature)
        elif name == "Status":
            values = np.full(6, self.status)
        else:
            raise KeyError(name)
        values = {m: int(v) for m, v in zip(MOTORS, values)}
        if name in self.misread:
            values["wrist_roll"] = self.misread.pop(name)
        return values

    def sync_write(self, name, values, *, normalize=True, num_retry=0) -> None:
        assert not normalize and name == "Goal_Position"
        self.writes.append((name, dict(values)))
        for motor, value in values.items():
            self.goal[MOTORS.index(motor)] = value

    def read_calibration(self) -> dict:
        return {
            m: MotorCalibration(c.id, c.drive_mode, c.homing_offset, c.range_min, c.range_max)
            for m, c in self.calibration.items()
        }

    def disable_torque(self, motors=None, num_retry=0) -> None:
        self.torque[:] = False

    def disconnect(self, disable_torque=True) -> None:
        if disable_torque:
            self.torque[:] = False


class FakeClock:
    """Time that only passes when somebody sleeps: tests run as fast as the code allows."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
