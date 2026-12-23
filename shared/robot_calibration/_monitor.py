"""The loop that watches the arm while it can move: 100 times a second it reads positions and motor
currents, looks for a collision or a pressed key, and only then passes on the next goal.

Three checks can freeze the arm (Arm.hold: goals := present positions, torque stays on):
  ceiling   a joint's filtered current is above its limit;
  gravity   the filtered current of shoulder_lift, elbow_flex or wrist_flex is far from what the
            weight of the arm explains at that pose. Pressing on the table takes load OFF the
            shoulder first, which a ceiling notices late; this notices the change itself;
  lag       a joint is not following its goal: it is further from where a healthy servo would be
            by now (the goal of a tenth of a second ago) than the arm's own weight explains.
Any key, Ctrl-C or SIGTERM does the same. After a freeze the Monitor raises Stop.
"""

from __future__ import annotations

import os
import select
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Self

import numpy as np
from _arm import Arm, ArmError, Reading
from _lerobot_io import DEG_PER_TICK, MOTORS
from kinematics import JointMap, gravity_torques

PITCH = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex: the joints that carry the arm's weight
FATAL_STATUS = 0b101100  # servo error bits for overheating, overcurrent and overload


class Stop(Exception):
    """The arm was frozen. `reason` is one of: key, ceiling, gravity, lag, servo, bus, error."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason, self.detail = reason, detail


class StopKey:
    """Any key pressed in the terminal, Ctrl-C or SIGTERM. Use as a context manager: it puts the
    terminal in a mode where single keys arrive at once and puts it back afterwards."""

    def __init__(self, stream=None):
        self._stream = sys.stdin if stream is None else stream
        self.available = self._stream.isatty()
        self._signal: str | None = None
        self._saved = self._handlers = None

    def __enter__(self) -> Self:
        if self.available:
            import termios
            import tty

            self._fd = self._stream.fileno()
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            termios.tcflush(self._fd, termios.TCIFLUSH)
        self._handlers = {
            s: signal.signal(s, self._on_signal) for s in (signal.SIGINT, signal.SIGTERM)
        }
        return self

    def __exit__(self, *exc) -> None:
        for number, handler in (self._handlers or {}).items():
            signal.signal(number, handler)
        if self._saved is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

    def _on_signal(self, number, frame) -> None:
        self._signal = "Ctrl-C" if number == signal.SIGINT else "SIGTERM"

    def pressed(self) -> str | None:
        """The key (or signal) that arrived since the last call, if any."""
        if self._signal:
            name, self._signal = self._signal, None
            return name
        if self.available and select.select([self._fd], [], [], 0)[0]:
            data = os.read(self._fd, 64)
            return (
                "Enter"
                if data[:1] in (b"\n", b"\r")
                else repr(data.decode(errors="replace"))[1:-1] or "key"
            )
        return None


@dataclass
class MonitorSettings:
    period: float = 0.01  # seconds per tick
    filter_ms: float = 150.0  # low-pass on the currents
    limit_scale: float = 1.0  # multiplies every current limit below
    ceilings_ma: tuple[float, ...] = (400.0, 1000.0, 800.0, 450.0, 300.0, 350.0)  # per motor
    gravity_floor_ma: tuple[float, ...] = (
        300.0,
        250.0,
        200.0,
    )  # least deviation that trips, per pitch joint
    gravity_sigmas: float = 6.0
    persist: int = 3  # ticks in a row a current check must fail
    # Measured on jon_desk at LeRobot's follower gain: a joint trails a moving goal by 95 to 120 ms
    # (3 to 3.6 degrees at 30 deg/s), and shoulder_lift and elbow_flex stand up to 3 degrees short
    # of a goal that does not move, under the arm's weight. The gain is so low that 6 degrees of
    # lag is a push of a few newtons at the gripper: this check is what notices contact first.
    lag_deg: float = 6.0  # allowed distance from the goal as it was lag_tau ago
    lag_tau: float = 0.10
    lag_s: float = 0.15
    max_temperature: float = 65.0
    min_volts: float = 9.5


class GravityModel:
    """current = a * gravity torque + b * direction of motion + c, per pitch joint, learned from
    what has been seen so far. Says nothing until it has seen enough different poses."""

    def __init__(
        self,
        capacity: int = 6000,
        refit_every: int = 100,
        min_samples: int = 300,
        min_torque_span: float = 0.05,
    ):
        self._rows: deque = deque(maxlen=capacity)
        self._refit_every, self._min_samples, self._min_span = (
            refit_every,
            min_samples,
            min_torque_span,
        )
        self._since_fit = 0
        self.coefficients = np.zeros((3, 3))
        self.spread = np.full(3, np.inf)
        self.ready = np.zeros(3, bool)

    def add(self, torque, direction, current) -> None:
        self._rows.append(np.concatenate([torque, direction, current]))
        self._since_fit += 1
        if self._since_fit >= self._refit_every and len(self._rows) >= self._min_samples:
            self._fit()

    def _fit(self) -> None:
        self._since_fit = 0
        rows = np.array(self._rows)
        for k in range(3):
            torque, direction, current = rows[:, k], rows[:, 3 + k], rows[:, 6 + k]
            span = np.percentile(torque, 95) - np.percentile(torque, 5)
            if span < self._min_span:
                self.ready[k] = False
                continue
            X = np.column_stack([torque, direction, np.ones(len(rows))])
            self.coefficients[k] = np.linalg.lstsq(X, current, rcond=None)[0]
            residual = current - X @ self.coefficients[k]
            self.spread[k] = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-9
            self.ready[k] = True

    def expected(self, torque, direction) -> np.ndarray:
        return (
            self.coefficients[:, 0] * torque
            + self.coefficients[:, 1] * direction
            + self.coefficients[:, 2]
        )


@dataclass
class _Log:
    time: list = field(default_factory=list)
    goal: list = field(default_factory=list)
    ticks: list = field(default_factory=list)
    current_ma: list = field(default_factory=list)
    filtered_ma: list = field(default_factory=list)
    load: list = field(default_factory=list)
    gravity_expected_ma: list = field(default_factory=list)


class Monitor:
    def __init__(
        self,
        arm: Arm,
        joint_map: JointMap,
        settings: MonitorSettings | None = None,
        key: StopKey | None = None,
        clock=time.perf_counter,
        sleep=time.sleep,
    ):
        self.arm, self.joint_map, self.key = arm, joint_map, key
        self.settings = settings or MonitorSettings()
        self._clock, self._sleep = clock, sleep
        self.gravity = GravityModel()
        self.log = _Log()
        self.last: Reading | None = None
        self.messages: list[str] = []  # things worth telling the user that did not stop the arm
        self._recent: deque = deque(maxlen=3)  # raw currents, for the median
        self._signed_recent: deque = deque(maxlen=3)
        self._filtered = self._signed_filtered = None
        self._over = np.zeros(6, int)
        self._off_gravity = np.zeros(3, int)
        self._lagging = np.zeros(6, int)
        self._trailing = None  # the goal as a servo follows it: delayed by lag_tau
        self._ticks = 0
        self._next = None
        self._previous_goal = None

    # -- one tick

    def tick(self, goal=None, watch_key: bool = True) -> Reading:
        """Read, check, then (if given) pass on a goal. Raises Stop once the arm has been frozen."""
        s = self.settings
        if self.key is not None and watch_key:
            pressed = self.key.pressed()
            if pressed:
                self._stop("key", pressed)
        try:
            reading = self.arm.read()
        except ArmError as e:
            self._stop("bus", str(e))
        self.last = reading
        self._ticks += 1

        # Filter: the median of three samples drops a corrupted packet, the low-pass the ripple.
        alpha = min(1.0, s.period / (s.filter_ms / 1000.0))
        direction_of_torque = np.sign(reading.load)
        self._recent.append(reading.current_ma)
        self._signed_recent.append(reading.current_ma * direction_of_torque)
        size, signed = np.median(self._recent, axis=0), np.median(self._signed_recent, axis=0)
        if self._filtered is None:
            self._filtered, self._signed_filtered = size.copy(), signed.copy()
        else:
            self._filtered += alpha * (size - self._filtered)
            self._signed_filtered += alpha * (signed - self._signed_filtered)

        # 1. ceiling
        over = self._filtered > np.array(s.ceilings_ma) * s.limit_scale
        self._over = np.where(over, self._over + 1, 0)
        if self._over.max() >= s.persist:
            j = int(self._over.argmax())
            self._stop(
                "ceiling",
                f"{MOTORS[j]} draws {self._filtered[j]:.0f} mA (limit {s.ceilings_ma[j] * s.limit_scale:.0f} mA)",
            )

        # 2. gravity
        moving_goal = self.arm.goal if goal is None else np.asarray(goal, float)
        previous = self._previous_goal if self._previous_goal is not None else moving_goal
        direction = np.sign(
            np.where(np.abs(moving_goal - previous) > 0.05, moving_goal - previous, 0.0)
        )[list(PITCH)]
        torque = gravity_torques(self.joint_map.angles(reading.ticks[:5]))[list(PITCH)]
        measured = self._signed_filtered[list(PITCH)]
        expected = self.gravity.expected(torque, direction)
        threshold = np.maximum(
            np.array(s.gravity_floor_ma) * s.limit_scale, s.gravity_sigmas * self.gravity.spread
        )
        off = self.gravity.ready & (np.abs(measured - expected) > threshold)
        self._off_gravity = np.where(off, self._off_gravity + 1, 0)
        if self._off_gravity.max() >= s.persist:
            k = int(self._off_gravity.argmax())
            self._stop(
                "gravity",
                f"{MOTORS[PITCH[k]]} draws {measured[k]:+.0f} mA where the arm's weight explains {expected[k]:+.0f} mA "
                f"(allowed difference {threshold[k]:.0f} mA)",
            )
        if self._ticks % 5 == 0:
            self.gravity.add(torque, direction, measured)

        # 3. lag
        if self.arm.goal is not None:
            if self._trailing is None:
                self._trailing = self.arm.goal.copy()
            self._trailing += min(1.0, s.period / s.lag_tau) * (self.arm.goal - self._trailing)
            lag = np.abs(self._trailing - reading.ticks) * DEG_PER_TICK
            limit = np.r_[
                np.full(5, s.lag_deg), 3 * s.lag_deg
            ]  # the gripper is geared and sprung differently
            self._lagging = np.where(lag > limit, self._lagging + 1, 0)
            if self._lagging.max() * s.period >= s.lag_s:
                j = int(self._lagging.argmax())
                self._stop("lag", f"{MOTORS[j]} is {lag[j]:.1f}° behind its goal")

        # 4. the servos' own complaints, one register every half second
        if self._ticks % 50 == 0:
            self._check_health()

        if goal is not None:
            try:
                self.arm.command(goal)
            except ArmError as e:
                self._stop("error", str(e))
        self._previous_goal = moving_goal.copy()

        log = self.log
        log.time.append(self._clock())
        log.goal.append(self.arm.goal.copy())
        log.ticks.append(reading.ticks)
        log.current_ma.append(reading.current_ma)
        log.filtered_ma.append(self._filtered.copy())
        log.load.append(reading.load)
        log.gravity_expected_ma.append(np.where(self.gravity.ready, expected, np.nan))

        now = self._clock()
        self._next = now + s.period if self._next is None else max(self._next + s.period, now)
        if self._next > now:
            self._sleep(self._next - now)
        return reading

    def _check_health(self) -> None:
        try:
            health = self.arm.health()
            complaint = self._complaint(health)
            if complaint:
                # A servo now and then answers with a wrong voltage or temperature, for one read.
                # On jon_desk the three wrist servos do: up to +11 °C and -1.2 V at rest, once
                # 73 °C for 36 in the middle of a run, and right again 2 ms later. A real fault is
                # still there in the median of five readings.
                readings = [health] + [self.arm.health() for _ in range(4)]
                health = {
                    name: {m: sorted(r[name][m] for r in readings)[2] for m in health[name]}
                    for name in health
                }
                confirmed = self._complaint(health)
                if confirmed is None:
                    self.messages.append(f"{complaint}: read once, not confirmed by four more")
                complaint = confirmed
        except ArmError as e:
            self._stop("bus", str(e))
        if complaint:
            self._stop("servo", complaint)
        for motor, status in health["Status"].items():
            note = f"{motor} reports status {int(status):#04x}"
            if int(status) and note not in self.messages:
                self.messages.append(note)

    def _complaint(self, health: dict) -> str | None:
        """What in the servos' own readings is a reason to freeze, if anything."""
        s = self.settings
        volts = min(health["Present_Voltage"].values()) / 10
        if volts < s.min_volts:
            return f"supply voltage fell to {volts:.1f} V"
        hottest = max(health["Present_Temperature"], key=health["Present_Temperature"].get)
        if health["Present_Temperature"][hottest] > s.max_temperature:
            return f"{hottest} is at {health['Present_Temperature'][hottest]} °C"
        for motor, status in health["Status"].items():
            if int(status) & FATAL_STATUS:
                return f"{motor} reports error status {int(status):#04x}"
        return None

    def _stop(self, reason: str, detail: str):
        self.arm.hold(f"{reason}: {detail}")
        raise Stop(reason, detail)

    # -- using the tick

    def now(self) -> float:
        """The monitor's clock, seconds."""
        return self._clock()

    def wait(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds / self.settings.period))):
            self.tick()

    def move(self, target, speed_deg_s: float) -> None:
        """Take the arm to `target` ticks (6,) with a smooth start and stop. The fastest joint peaks
        at speed_deg_s."""
        start = self.arm.goal.astype(float)
        delta = np.asarray(target, float) - start
        largest = np.abs(delta).max() * DEG_PER_TICK
        steps = max(1, int(np.ceil(1.5 * largest / speed_deg_s / self.settings.period)))
        for k in range(1, steps + 1):
            x = k / steps
            self.tick(start + x * x * (3 - 2 * x) * delta)

    def settle(self, window: float = 0.3, timeout: float = 3.0, still: float = 2.0) -> np.ndarray:
        """Wait until no joint moves more than `still` ticks within `window` seconds. Returns the
        median position over that window (or over the last one, when the timeout comes first)."""
        n = max(3, round(window / self.settings.period))
        recent: deque = deque(maxlen=n)
        for _ in range(round(timeout / self.settings.period)):
            recent.append(self.tick().ticks)
            if len(recent) == n and np.ptp(np.array(recent), axis=0).max() <= still:
                break
        return np.median(np.array(recent), axis=0)

    def while_running(self, work):
        """Run work() in a thread and keep watching the arm until it is done. Returns its result."""
        box: dict = {}

        def run() -> None:
            try:
                box["value"] = work()
            except BaseException as e:  # noqa: BLE001 (handed to the caller below)
                box["error"] = e

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        while thread.is_alive():
            self.tick()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def wait_for_key(self) -> str:
        """Keep watching until a key arrives. Enter means "go on"; any other key freezes the arm."""
        if self.key is None:
            return "Enter"
        while True:
            pressed = self.key.pressed()
            if pressed == "Enter":
                return pressed
            if pressed:
                self._stop("key", pressed)
            self.tick(watch_key=False)

    def peaks(self) -> dict:
        """Largest filtered current seen per motor, mA."""
        if not self.log.filtered_ma:
            return {}
        return dict(zip(MOTORS, np.max(self.log.filtered_ma, axis=0).round(0).tolist()))

    def save(self, path) -> None:
        if not self.log.time:
            return
        np.savez_compressed(
            path, motors=np.array(MOTORS), **{k: np.array(v) for k, v in vars(self.log).items()}
        )
