#!/usr/bin/env python3
"""
Drive an SO-101 follower arm from the keyboard while watching its cameras.

    python so101_keyboard_teleop.py                 # every camera that answers
    python so101_keyboard_teleop.py --cameras 0 2   # only these camera indices
    python so101_keyboard_teleop.py --no-robot      # cameras only (find the indices)
    python so101_keyboard_teleop.py --log run.csv   # also record targets, positions, load, current
    python so101_keyboard_teleop.py --cameras 0 1 --overhead 0 --claw 1   # pick cameras' roles
    python so101_keyboard_teleop.py --port /dev/ttyACM0 --robot-id my_follower

The follower's serial port is --port, else $SO101_PORT, else the only USB serial port
found (with the leader arm plugged in too, there are two: give --port or set SO101_PORT).

Keys work while the window is focused. Hold a key to keep a joint moving.

    Q / A   shoulder_pan    + / -
    W / S   shoulder_lift   + / -
    E / D   elbow_flex      + / -
    R / F   wrist_flex      + / -
    T / G   wrist_roll      + / -
    Y / H   gripper         open / close
    - / =   slower / faster
    SPACE   glide back to the pose the arm had at startup
    ENTER   turn torque back on after a servo's own protection cut it
    ESC     glide back to the startup pose, release the motors and quit
            (ESC again while it glides: release right away; the arm will drop)
    P       pick up the Quoridor pawn (see pawn_pick.py); any joint key stops it
    C       calibrate the pawn pick (once; the arm goes limp and you guide it)
    K       redo only the claw camera step of that calibration

Contact feedback:
  Every cycle the program reads each servo's load (effort, % of its max torque) and
  current. A joint counts as blocked when it is being driven, its target is well ahead
  of it, and it has barely moved for a moment: it hit the table, an object, or is
  too weak to lift. It then eases off and keeps pushing with a moderate effort only
  (squeezing, for the gripper) so the servo's own overload protection, which cuts
  torque after a couple of seconds above Overload_Torque (80 %, gripper 25 %),
  never trips. Holding the key keeps that effort up, releasing it holds what is
  there, the opposite key backs off.

Safety built in:
  * the arm holds its current pose when torque comes on (no jump at startup);
  * targets stay inside the calibrated joint limits;
  * a target never runs more than MAX_LEAD ahead of where the joint really is;
  * on quit (ESC, closing the window, Ctrl+C or an error) the arm returns to
    its startup pose, which was a resting pose, before torque is released.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass

# pygame first: OpenCV's bundled ffmpeg carries its own (newer) SDL2. macOS then warns about
# duplicate "SDL..." classes; loading pygame's copy first keeps pygame on its own classes.
import pygame  # isort: skip
import cv2  # isort: skip

PORT_ENV = "SO101_PORT"  # environment variable naming the follower's serial port
DEFAULT_ROBOT_ID = "SO101"  # name of ~/.cache/huggingface/lerobot/calibration/robots/so_follower/SO101.json

# motor name, key for +, key for -, labels for those keys
JOINTS = [
    ("shoulder_pan", pygame.K_q, pygame.K_a, "Q", "A"),
    ("shoulder_lift", pygame.K_w, pygame.K_s, "W", "S"),
    ("elbow_flex", pygame.K_e, pygame.K_d, "E", "D"),
    ("wrist_flex", pygame.K_r, pygame.K_f, "R", "F"),
    ("wrist_roll", pygame.K_t, pygame.K_g, "T", "G"),
    ("gripper", pygame.K_y, pygame.K_h, "Y", "H"),
]
MOTORS = [j[0] for j in JOINTS]
GRIPPER_CLOSE = -1  # gripper 0 % is closed, 100 % open

ARM_SPEED = 40.0  # degrees per second at 1x
GRIPPER_SPEED = 60.0  # percent of the gripper's range per second at 1x
SPEED_LEVELS = [0.25, 0.5, 1.0, 1.5, 2.0]
RETURN_ARM_SPEED = 30.0  # deg/s when gliding back to the startup pose
RETURN_GRIPPER_SPEED = 50.0  # %/s
MAX_LEAD = 15.0  # how far (deg or %) a target may run ahead of the measured position
LIMIT_MARGIN = 3.0  # stay this far (deg or %) inside the calibrated limits
ARRIVE_TOLERANCE = 4.0  # deg or %: close enough to call a pose reached
SETTLE_TIMEOUT = 2.0  # s to wait for the joints after the targets reached the pose
LOOP_HZ = 60
STEPS_PER_TURN = 4095  # STS3215 encoders: 4096 steps per revolution

# Contact detection: a joint driven for CONTACT_TIME, whose target is CONTACT_ERR ahead of it
# and which moved less than CONTACT_STALL over the last CONTACT_TIME, is blocked.
CONTACT_ERR = 4.0  # deg (gripper: %)
CONTACT_STALL = 1.0  # deg (gripper: %)
CONTACT_TIME = 0.3  # s
# Pawn-pick moves are slow and the joints carry the arm's weight, so they stick, then slip:
# a joint can trail its target by a few degrees without moving for a moment. Under a pick,
# an arm joint must trail by more, for longer, to count as blocked.
CONTACT_ERR_TASK = 8.0  # deg
CONTACT_TIME_TASK = 0.5  # s
# Once blocked, keep the servo's effort (Present_Load, % of max torque) around these values.
CONTACT_EFFORT = 35.0  # arm joints; the servos cut torque if held above 80 %
GRIP_EFFORT = 15.0  # gripper; its servo cuts torque if held above 25 %
EFFORT_BAND = 4.0  # dead band around the effort to hold
RELAX_RATE = 20.0  # deg/s (or %/s) the target backs off while effort is too high
TIGHTEN_RATE = 8.0  # deg/s (or %/s) it advances while effort is too low and the key is held
HOT_C = 55  # warn at this servo temperature (Celsius)
CURRENT_MA_PER_STEP = 6.5  # STS3215 Present_Current unit
STATUS_BITS = {0x01: "voltage error", 0x02: "sensor error", 0x04: "overheating", 0x08: "overcurrent", 0x20: "overload"}
HEALTH_REGISTERS = ("Status", "Present_Temperature", "Torque_Enable")  # read in turn, one per cycle

if sys.platform == "darwin":
    CAMERA_BACKEND = cv2.CAP_AVFOUNDATION
elif sys.platform.startswith("linux"):
    CAMERA_BACKEND = cv2.CAP_V4L2
else:
    CAMERA_BACKEND = cv2.CAP_ANY

# colours
BG = (16, 17, 21)
PANEL = (27, 28, 34)
TEXT = (230, 231, 236)
DIM = (140, 142, 152)
ACCENT = (96, 170, 255)
HELD = (38, 58, 92)
TRACK = (58, 60, 70)
WARN = (255, 176, 64)
ERROR = (255, 96, 96)
OK = (110, 210, 130)


# --------------------------------------------------------------------------- cameras


class CameraStream:
    """Reads one camera on a background thread and keeps the newest frame."""

    def __init__(self, index: int, cap: cv2.VideoCapture, first_frame):
        self.index = index
        self.cap = cap
        self._frame = first_frame
        self._time = time.monotonic()  # when the newest frame was read
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._fps = 0.0
        self._thread = threading.Thread(target=self._run, name=f"camera-{index}", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            now = time.monotonic()
            with self._lock:
                self._frame = frame
                self._time = now
                dt = now - last
                if dt > 0:
                    self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt) if self._fps else 1.0 / dt
            last = now

    def latest(self):
        with self._lock:
            return self._frame, self._fps

    def latest_stamped(self):
        """Newest frame and the time.monotonic() at which it was read."""
        with self._lock:
            return self._frame, self._time

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()


def open_camera(index: int, width: int, height: int, timeout_s: float = 3.0):
    """Open camera `index` and wait for a first frame. Returns a CameraStream or None."""
    cap = cv2.VideoCapture(index, CAMERA_BACKEND)
    if not cap.isOpened():
        cap.release()
        return None
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            return CameraStream(index, cap, frame)
        time.sleep(0.05)
    cap.release()
    return None


def open_cameras(
    indices: list[int] | None, width: int, height: int, max_probe: int, sizes: dict[int, tuple[int, int]] | None = None
) -> list[CameraStream]:
    """Open cameras at width x height, except those given their own size in `sizes`."""
    sizes = sizes or {}
    streams = []
    if indices is None:  # probe 0, 1, 2, ... until two indices in a row give nothing
        print("Looking for cameras ...")
        misses = 0
        for index in range(max_probe):
            stream = open_camera(index, *sizes.get(index, (width, height)))
            if stream is None:
                misses += 1
                if misses >= 2:
                    break
                continue
            misses = 0
            streams.append(stream)
    else:
        for index in indices:
            stream = open_camera(index, *sizes.get(index, (width, height)))
            if stream is None:
                print(f"  camera {index}: could not open it or get a frame, skipping")
            else:
                streams.append(stream)
    for s in streams:
        h, w = s.latest()[0].shape[:2]
        print(f"  camera {s.index}: {w}x{h}")
    if not streams:
        if sys.platform == "darwin":
            print(
                "No camera gave a picture. On macOS, the app you run this from (Terminal, iTerm, VS Code...)\n"
                "needs camera access: System Settings > Privacy & Security > Camera. Grant it and run again."
            )
        else:
            print(
                "No camera gave a picture. Check that the cameras show up as /dev/video*, and that your user\n"
                "may open them (on most distributions: be in the 'video' group)."
            )
    return streams


# --------------------------------------------------------------------------- serial port


def find_serial_ports() -> list[str]:
    """USB serial ports that could be the arm's servo controller board."""
    if sys.platform == "darwin":
        patterns = ["/dev/tty.usbmodem*", "/dev/tty.usbserial*", "/dev/tty.wchusbserial*"]
    else:
        patterns = ["/dev/ttyACM*", "/dev/ttyUSB*"]
    return sorted({p for pattern in patterns for p in glob.glob(pattern)})


def resolve_port(port: str | None) -> str:
    """--port if given, else $SO101_PORT, else the only USB serial port there is."""
    if port:
        return port
    if os.environ.get(PORT_ENV):
        return os.environ[PORT_ENV]
    ports = find_serial_ports()
    if len(ports) == 1:
        print(f"Using {ports[0]}, the only USB serial port found (choose another with --port).")
        return ports[0]
    if not ports:
        raise SystemExit(
            "No USB serial port found. Is the follower arm's controller board plugged in and powered?\n"
            "If it is, give its port with --port (lerobot-find-port finds it)."
        )
    raise SystemExit(
        "Several USB serial ports could be the follower arm:\n    "
        + "\n    ".join(ports)
        + f"\nChoose one with --port, or set it once per terminal: export {PORT_ENV}=<port>\n"
        "lerobot-find-port tells which is which (it asks you to unplug the arm)."
    )


# --------------------------------------------------------------------------- arm


class Arm:
    """The SO-101 follower through lerobot, in degrees (gripper in 0-100 %)."""

    def __init__(self, port: str, robot_id: str):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.port = port
        self.robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True))
        if not self.robot.calibration:
            path = self.robot.calibration_fpath
            others = sorted(p.stem for p in path.parent.glob("*.json")) if path.parent.is_dir() else []
            hint = f"Your follower calibrations: {', '.join(others)}. Pass yours with --robot-id.\n" if others else ""
            raise SystemExit(
                f"No calibration file at {path}.\n{hint}"
                f"Or calibrate this arm: lerobot-calibrate --robot.type=so101_follower "
                f"--robot.port={port} --robot.id={robot_id}"
            )
        self.limits = {}
        for motor, cal in self.robot.calibration.items():
            if motor == "gripper":
                self.limits[motor] = (0.0, 100.0)
            else:
                mid = (cal.range_min + cal.range_max) / 2
                self.limits[motor] = (
                    (cal.range_min - mid) * 360 / STEPS_PER_TURN,
                    (cal.range_max - mid) * 360 / STEPS_PER_TURN,
                )
        self.overload = {m: 80.0 for m in MOTORS}  # % load at which the servo protects itself
        self.connected = False

    def connect(self) -> dict[str, float]:
        bus = self.robot.bus
        bus.connect()
        self.connected = True
        if not self.robot.is_calibrated:
            raise SystemExit(
                f"The motors on {self.port} hold a different calibration than {self.robot.calibration_fpath}.\n"
                "Is --port the follower arm? If it is, recalibrate with lerobot-calibrate."
            )
        # Torque is still off. Make the goal equal to where each joint is now, so that enabling
        # torque holds the arm where it rests instead of snapping to an old goal.
        raw = bus.sync_read("Present_Position", normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", raw, normalize=False)
        self.robot.configure()  # writes PID gains and gripper current limits, then enables torque
        overload = bus.sync_read("Overload_Torque", normalize=False, num_retry=3)
        self.overload = {m: float(overload[m]) for m in MOTORS}
        return self.read()

    def read(self) -> dict[str, float]:
        pos = self.robot.bus.sync_read("Present_Position", num_retry=2)
        return {m: float(pos[m]) for m in MOTORS}

    def read_effort(self) -> tuple[dict[str, float], dict[str, float]]:
        """Signed load in % of max torque, and current in mA."""
        bus = self.robot.bus
        load = bus.sync_read("Present_Load", normalize=False, num_retry=1)
        current = bus.sync_read("Present_Current", normalize=False, num_retry=1)
        return (
            {m: load[m] / 10.0 for m in MOTORS},
            {m: current[m] * CURRENT_MA_PER_STEP for m in MOTORS},
        )

    def read_register(self, name: str) -> dict[str, int]:
        return self.robot.bus.sync_read(name, normalize=False, num_retry=1)

    def write(self, targets: dict[str, float]) -> None:
        self.robot.bus.sync_write("Goal_Position", {m: float(v) for m, v in targets.items()})

    def release_torque(self) -> None:
        """Let the arm go limp so it can be moved by hand (it will sag under its own weight)."""
        self.robot.bus.disable_torque(num_retry=2)

    def reenable_torque(self) -> dict[str, float]:
        """Hold every joint where it is now and turn torque back on."""
        bus = self.robot.bus
        raw = bus.sync_read("Present_Position", normalize=False, num_retry=3)
        bus.sync_write("Goal_Position", raw, normalize=False)
        bus.enable_torque(num_retry=2)
        return self.read()

    def disconnect(self) -> None:
        if self.connected:
            self.connected = False
            self.robot.disconnect()  # releases torque


# --------------------------------------------------------------------------- control


@dataclass
class Contact:
    direction: int  # +1 or -1: the way the joint was pushing
    position: float  # where it stopped


class Controller:
    """Turns held keys into joint targets and watches for contact.

    Modes: manual, return (glide to the start pose), park (glide, then quit),
    task (glide to goals set by a pawn-pick task), teach (torque off, the arm is moved by hand).
    """

    def __init__(self, start: dict[str, float], limits: dict[str, tuple[float, float]], overload: dict[str, float]):
        self.start = dict(start)
        self.target = dict(start)
        self.present = dict(start)
        self.goal = dict(start)  # where return/park/task modes glide to
        self.rate = {m: RETURN_GRIPPER_SPEED if m == "gripper" else RETURN_ARM_SPEED for m in MOTORS}
        self.limits = limits
        self.overload = overload
        self.setpoint = {
            m: min(GRIP_EFFORT if m == "gripper" else CONTACT_EFFORT, 0.7 * overload[m]) for m in MOTORS
        }
        self.speed_idx = SPEED_LEVELS.index(1.0)
        self.mode = "manual"
        self.arrived = False
        self._targets_reached_at: float | None = None
        # feedback read from the servos
        self.load = {m: 0.0 for m in MOTORS}
        self.current_ma = {m: 0.0 for m in MOTORS}
        self.temperature: dict[str, int] = {}
        self.alarm: dict[str, str] = {}
        self.torque_on = {m: True for m in MOTORS}
        # contact detection
        self.contact: dict[str, Contact | None] = {m: None for m in MOTORS}
        self._history: deque[tuple[float, dict[str, float]]] = deque()
        self._driven = {m: (0, 0.0) for m in MOTORS}  # (direction, since when)

    # ---- speed and modes

    @property
    def speed(self) -> float:
        return SPEED_LEVELS[self.speed_idx]

    def faster(self) -> None:
        self.speed_idx = min(self.speed_idx + 1, len(SPEED_LEVELS) - 1)

    def slower(self) -> None:
        self.speed_idx = max(self.speed_idx - 1, 0)

    def go_to_start(self, mode: str) -> None:
        self.goal = dict(self.start)
        self.rate = {m: RETURN_GRIPPER_SPEED if m == "gripper" else RETURN_ARM_SPEED for m in MOTORS}
        self.mode = mode
        self.arrived = False
        self._targets_reached_at = None

    def move_to(self, goal: dict[str, float], arm_speed: float, gripper_speed: float, coordinated: bool = True) -> None:
        """Task mode: glide to `goal` (joints not in it keep their goal).

        coordinated: arm joints get speeds that make them all arrive together, the furthest at
        arm_speed; otherwise each arm joint may move at arm_speed (for goals updated every cycle).
        """
        base = dict(self.goal) if self.mode == "task" else dict(self.target)
        base.update({m: self._reachable(m, v) for m, v in goal.items()})
        self.goal = base
        arm = [m for m in MOTORS if m != "gripper"]
        duration = max(abs(self.goal[m] - self.target[m]) for m in arm) / arm_speed if coordinated else 0.0
        for m in arm:
            self.rate[m] = max(abs(self.goal[m] - self.target[m]) / duration, 0.5) if duration > 0 else arm_speed
        self.rate["gripper"] = gripper_speed
        self.mode = "task"
        self.arrived = False
        self._targets_reached_at = None

    def set_goal(self, goal: dict[str, float]) -> None:
        """Task mode: change goals, keeping the speeds of the last move_to."""
        self.goal.update({m: self._reachable(m, v) for m, v in goal.items()})
        self.arrived = False
        self._targets_reached_at = None

    def _reachable(self, motor: str, value: float) -> float:
        """Task goals stay where targets may go (see _soft_limits)."""
        lo, hi = self._soft_limits(motor)
        return min(max(float(value), lo), hi)

    def _soft_limits(self, motor: str) -> tuple[float, float]:
        """The calibrated limits, LIMIT_MARGIN in. A pawn pick may close the gripper fully:
        thin objects are only a few % wide, and its effort is regulated once it grips."""
        lo, hi = self.limits[motor]
        if motor == "gripper" and self.mode == "task":
            return lo, hi - LIMIT_MARGIN
        return lo + LIMIT_MARGIN, hi - LIMIT_MARGIN

    def hold_here(self) -> None:
        """Forget targets and contacts: hold wherever the joints are now."""
        self.target = dict(self.present)
        self.goal = dict(self.present)
        self.contact = {m: None for m in MOTORS}
        self._history.clear()

    # ---- feedback

    def update_health(self, register: str, values: dict[str, int]) -> None:
        if register == "Status":
            self.alarm = {
                m: ", ".join(text for bit, text in STATUS_BITS.items() if v & bit) for m, v in values.items() if v
            }
        elif register == "Present_Temperature":
            self.temperature = dict(values)
        elif register == "Torque_Enable":
            self.torque_on = {m: bool(v) for m, v in values.items()}

    def state(self, motor: str) -> str | None:
        c = self.contact[motor]
        if c is None:
            return None
        return "gripping" if motor == "gripper" and c.direction == GRIPPER_CLOSE else "blocked"

    def messages(self) -> list[tuple[str, tuple[int, int, int]]]:
        """What to tell the user about contact and servo health, most urgent first."""
        out = []
        cut = [m for m in MOTORS if not self.torque_on.get(m, True)]
        if cut and self.mode != "teach":
            out.append((f"torque cut on {', '.join(cut)} (servo protection): ENTER turns it back on", ERROR))
        for m, text in self.alarm.items():
            out.append((f"{m}: servo reports {text}", ERROR))
        for m in MOTORS:
            state = self.state(m)
            if state == "gripping":
                out.append((f"gripping something, squeezing at {abs(self.load[m]):.0f}% effort", OK))
            elif state == "blocked":
                out.append((f"{m} is blocked, pushing at {abs(self.load[m]):.0f}% effort", WARN))
        for m, temp in self.temperature.items():
            if temp >= HOT_C:
                out.append((f"{m} is hot ({temp}°C), let it rest", WARN))
        return out

    # ---- control step

    def step(self, held: dict[str, int], dt: float, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        self._remember(now)
        if self.mode == "teach":  # torque is off: follow the arm, so that torque on holds it where it is
            self.target = dict(self.present)
            self.contact = {m: None for m in MOTORS}
            return
        if self.mode in ("return", "task") and any(held.values()):
            self.mode = "manual"  # touching a key takes over again

        if self.mode == "manual":
            command = {m: held.get(m, 0) for m in MOTORS}
        else:
            command = {}
            for m in MOTORS:
                d = _sign(self.goal[m] - self.target[m])
                if d == 0 and abs(self.goal[m] - self.present[m]) >= CONTACT_ERR:
                    d = _sign(self.goal[m] - self.present[m])  # target is there, the joint is not: still driven
                command[m] = d

        for m in MOTORS:
            d = command[m]
            if self._driven[m][0] != d:
                self._driven[m] = (d, now)
            c = self.contact[m]
            if c is not None:
                moved = self._moved_over(m, CONTACT_TIME, now)
                if d == -c.direction or (moved is not None and moved * c.direction >= 2 * CONTACT_STALL):
                    self.contact[m] = c = None  # backing off, or whatever blocked it gave way
            if c is not None:
                self._hold_effort(m, c, push=(d == c.direction), dt=dt)
            elif d:
                if self.mode == "manual":
                    rate = (GRIPPER_SPEED if m == "gripper" else ARM_SPEED) * self.speed
                    self._move(m, d * rate * dt, keep_in_limits=True)
                else:
                    rate = self.rate[m]
                    if abs(self.goal[m] - self.target[m]) <= rate * dt:
                        self.target[m] = self.goal[m]
                    else:
                        self._move(m, d * rate * dt, keep_in_limits=self.mode == "task")
                self._detect_contact(m, d, now)

        if self.mode != "manual":
            self._check_arrival(now)

    def _move(self, motor: str, delta: float, keep_in_limits: bool) -> None:
        old = self.target[motor]
        new = old + delta
        if keep_in_limits:
            lo, hi = self._soft_limits(motor)
            # never push further out, but a joint already past the margin may stay there
            new = min(max(new, min(lo, old)), max(hi, old))
        # do not let the target run away from where the joint really is
        here = self.present[motor]
        if delta > 0:
            new = max(old, min(new, here + MAX_LEAD))
        elif delta < 0:
            new = min(old, max(new, here - MAX_LEAD))
        self.target[motor] = new

    def _detect_contact(self, motor: str, direction: int, now: float) -> None:
        slow = self.mode == "task" and motor != "gripper"
        window = CONTACT_TIME_TASK if slow else CONTACT_TIME
        driven_dir, since = self._driven[motor]
        if driven_dir != direction or now - since < window:
            return
        moved = self._moved_over(motor, window, now)
        lead = (self.target[motor] - self.present[motor]) * direction
        if moved is not None and lead >= (CONTACT_ERR_TASK if slow else CONTACT_ERR) and moved * direction < CONTACT_STALL:
            self.contact[motor] = Contact(direction, self.present[motor])

    def _hold_effort(self, motor: str, c: Contact, push: bool, dt: float) -> None:
        """While blocked: ease the target off when the servo works too hard, press on when asked."""
        effort = abs(self.load[motor])
        setpoint = self.setpoint[motor]
        if effort > setpoint + EFFORT_BAND:
            ahead = (self.target[motor] - c.position) * c.direction
            if ahead > 0:  # back off, but not past where the contact happened
                self.target[motor] -= c.direction * min(RELAX_RATE * dt, ahead)
        elif push and effort < setpoint - EFFORT_BAND:
            self._move(motor, c.direction * TIGHTEN_RATE * dt, keep_in_limits=True)

    def _check_arrival(self, now: float) -> None:
        free = [m for m in MOTORS if self.contact[m] is None]
        if any(self.target[m] != self.goal[m] for m in free):
            self._targets_reached_at = None
            return
        if self._targets_reached_at is None:
            self._targets_reached_at = now
        close = all(abs(self.present[m] - self.goal[m]) <= ARRIVE_TOLERANCE for m in free)
        if close or now - self._targets_reached_at > SETTLE_TIMEOUT:
            self.arrived = True
            if self.mode == "return":
                self.mode = "manual"

    def _remember(self, now: float) -> None:
        self._history.append((now, dict(self.present)))
        while self._history and now - self._history[0][0] > max(2 * CONTACT_TIME, CONTACT_TIME_TASK + 0.2):
            self._history.popleft()

    def _moved_over(self, motor: str, seconds: float, now: float) -> float | None:
        """How far the joint moved in the last `seconds` (None if not enough history yet)."""
        past = None
        for t, present in self._history:
            if now - t >= seconds:
                past = present[motor]
            else:
                break
        return None if past is None else self.present[motor] - past


def _sign(x: float) -> int:
    return int(x > 0) - int(x < 0)


def park_blocking(arm: Arm, ctrl: Controller, timeout_s: float = 10.0) -> None:
    """Without the UI: glide back to the startup pose so releasing torque is safe."""
    print("Returning the arm to its startup pose before releasing the motors ...")
    ctrl.go_to_start("park")
    deadline = time.monotonic() + timeout_s
    last = time.monotonic()
    while not ctrl.arrived and time.monotonic() < deadline:
        now = time.monotonic()
        dt, last = min(now - last, 0.1), now
        try:
            ctrl.present = arm.read()
            ctrl.load, ctrl.current_ma = arm.read_effort()
        except (ConnectionError, RuntimeError, OSError):
            pass
        ctrl.step({m: 0 for m in MOTORS}, dt, now)
        arm.write(ctrl.target)
        time.sleep(1 / 50)


# --------------------------------------------------------------------------- drawing


def draw_text(screen, font, text, pos, color=TEXT):
    surf = font.render(text, True, color)
    screen.blit(surf, pos)
    return surf.get_width()


def draw_overlay(screen, shapes, origin, scale, font) -> None:
    """Shapes given in camera pixels: (kind, ...) with kind dots, circle, cross or text."""
    ox, oy = origin

    def at(p):
        return int(ox + p[0] * scale), int(oy + p[1] * scale)

    for shape in shapes:
        kind = shape[0]
        if kind == "dots":
            for p in shape[1]:
                pygame.draw.circle(screen, shape[2], at(p), 2)
        elif kind == "circle":
            pygame.draw.circle(screen, shape[3], at(shape[1]), max(3, int(shape[2] * scale)), 2)
        elif kind == "cross":
            x, y = at(shape[1])
            r = shape[2]
            pygame.draw.line(screen, shape[3], (x - r, y), (x + r, y), 2)
            pygame.draw.line(screen, shape[3], (x, y - r), (x, y + r), 2)
        elif kind == "text":
            label = font.render(shape[2], True, shape[3], (0, 0, 0))
            screen.blit(label, at(shape[1]))


def draw_cameras(screen, rect: pygame.Rect, streams: list[CameraStream], font, overlays=None) -> None:
    overlays = overlays or {}
    if not streams:
        msg = "No cameras (see the terminal for details)"
        surf = font.render(msg, True, DIM)
        screen.blit(surf, surf.get_rect(center=rect.center))
        return
    n = len(streams)
    fh, fw = streams[0].latest()[0].shape[:2]

    def picture_scale(cols):  # how big the pictures get with this many columns
        return min(rect.w / cols / fw, rect.h / math.ceil(n / cols) / fh)

    cols = max(range(1, n + 1), key=picture_scale)
    rows = math.ceil(n / cols)
    tile_w, tile_h = rect.w // cols, rect.h // rows
    for i, stream in enumerate(streams):
        cell = pygame.Rect(rect.x + (i % cols) * tile_w, rect.y + (i // cols) * tile_h, tile_w, tile_h)
        cell.inflate_ip(-10, -10)
        frame, fps = stream.latest()
        h, w = frame.shape[:2]
        scale = min(cell.w / w, cell.h / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        img = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        surf = pygame.image.frombuffer(img.tobytes(), (nw, nh), "RGB")
        x, y = cell.centerx - nw // 2, cell.centery - nh // 2
        screen.blit(surf, (x, y))
        if stream.index in overlays:
            draw_overlay(screen, overlays[stream.index], (x, y), scale, font)
        label = font.render(f" camera {stream.index}  {w}x{h}  {fps:4.1f} fps ", True, TEXT, (0, 0, 0))
        label.set_alpha(200)
        screen.blit(label, (x + 6, y + 6))


def draw_messages(screen, rect: pygame.Rect, messages, font) -> None:
    """Contact and health messages as banners along the bottom of the camera area."""
    y = rect.bottom - 12
    for text, color in reversed(messages[:4]):
        surf = font.render(text, True, color)
        box = surf.get_rect(midbottom=(rect.centerx, y)).inflate(24, 12)
        pygame.draw.rect(screen, (0, 0, 0), box, border_radius=8)
        pygame.draw.rect(screen, color, box, width=2, border_radius=8)
        screen.blit(surf, surf.get_rect(center=box.center))
        y = box.top - 8


def draw_panel(screen, rect, fonts, arm, ctrl, held, status, loop_hz, extra_lines=()) -> None:
    big, font, small = fonts
    pygame.draw.rect(screen, PANEL, rect)
    x, y = rect.x + 18, rect.y + 14
    draw_text(screen, big, "SO-101 follower", (x, y))
    y += 36

    if arm is None:
        draw_text(screen, font, "No robot (--no-robot)", (x, y), DIM)
        y += 30
    else:
        mode_text = {
            "manual": "manual",
            "return": "returning to start pose",
            "park": "parking, then quit",
            "task": "pawn pick running",
            "teach": "calibrating (limp)",
        }
        all_on = all(ctrl.torque_on.values())
        if ctrl.mode == "teach":
            draw_text(screen, font, "Torque OFF", (x, y), WARN)
        else:
            draw_text(screen, font, "Torque ON" if all_on else "Torque CUT", (x, y), OK if all_on else ERROR)
        draw_text(screen, font, f"mode: {mode_text[ctrl.mode]}", (x + 120, y), ACCENT if ctrl.mode == "manual" else WARN)
        y += 22
        speed = ctrl.speed
        draw_text(
            screen, font, f"speed {speed:g}x  ({ARM_SPEED * speed:.0f}°/s, gripper {GRIPPER_SPEED * speed:.0f}%/s)", (x, y)
        )
        y += 28

        bar_w = rect.w - 36
        for motor, _, _, k_plus, k_minus in JOINTS:
            lo, hi = arm.limits[motor]
            unit = "%" if motor == "gripper" else "°"
            state = ctrl.state(motor)
            row = pygame.Rect(rect.x + 8, y - 4, rect.w - 16, 66)
            if state:
                pygame.draw.rect(screen, (60, 52, 30) if state == "blocked" else (30, 60, 40), row, border_radius=6)
            elif held.get(motor):
                pygame.draw.rect(screen, HELD, row, border_radius=6)
            draw_text(screen, font, f"{k_plus}/{k_minus}", (x, y), ACCENT)
            w = draw_text(screen, font, motor, (x + 46, y))
            if state:
                draw_text(screen, small, state.upper(), (x + 54 + w, y + 2), WARN if state == "blocked" else OK)
            value = f"{ctrl.present[motor]:+7.1f}{unit}"
            draw_text(screen, font, value, (rect.right - 18 - font.size(value)[0], y))
            y += 22

            # position: white dot = joint, blue mark = target
            track = pygame.Rect(x, y + 4, bar_w, 6)
            pygame.draw.rect(screen, TRACK, track, border_radius=3)

            def to_x(v):
                return track.x + int(track.w * min(1.0, max(0.0, (v - lo) / (hi - lo))))

            tx = to_x(ctrl.target[motor])
            pygame.draw.polygon(screen, ACCENT, [(tx, track.y - 1), (tx - 5, track.y - 8), (tx + 5, track.y - 8)])
            pygame.draw.circle(screen, TEXT, (to_x(ctrl.present[motor]), track.centery), 6)
            y += 18

            # effort: bar of |load| from 0 to 100 %, red tick = where the servo protects itself
            effort = abs(ctrl.load[motor])
            over = arm.overload[motor]
            draw_text(screen, small, "effort", (x, y), DIM)
            eb = pygame.Rect(x + 56, y + 5, 120, 6)
            pygame.draw.rect(screen, TRACK, eb, border_radius=3)
            color = OK if effort < ctrl.setpoint[motor] + EFFORT_BAND else WARN if effort < over else ERROR
            fill = eb.copy()
            fill.w = int(eb.w * min(1.0, effort / 100))
            if fill.w:
                pygame.draw.rect(screen, color, fill, border_radius=3)
            ox = eb.x + int(eb.w * over / 100)
            pygame.draw.line(screen, ERROR, (ox, eb.y - 3), (ox, eb.bottom + 2), 2)
            text = f"{ctrl.load[motor]:+4.0f}%  {ctrl.current_ma[motor]:5.0f} mA"
            temp = ctrl.temperature.get(motor)
            if temp is not None:
                text += f"  {temp}°C"
            draw_text(screen, small, text, (eb.right + 10, y), WARN if temp and temp >= HOT_C else DIM)
            y += 26

        draw_text(screen, small, "dot: joint  blue: target  red tick: servo overload", (x, y), DIM)
        y += 22

    for text, color in extra_lines:
        draw_text(screen, small, text, (x, y), color)
        y += 18
    if extra_lines:
        y += 6

    help_lines = [
        ("hold a key", "move that joint (Y/H: gripper)"),
        ("- / =", "slower / faster"),
        ("SPACE", "glide back to the startup pose"),
        ("ESC", "glide back, release the motors, quit"),
    ]
    if extra_lines:
        help_lines.append(("P / C", "pick up the pawn / calibrate the pick"))
        help_lines.append(("K", "redo only the claw camera step"))
    for key, what in help_lines:
        draw_text(screen, small, key, (x, y), ACCENT)
        draw_text(screen, small, what, (x + 86, y), DIM)
        y += 18

    bottom = rect.bottom - 26
    if status:
        text, color = status
        draw_text(screen, small, text, (x, bottom - 20), color)
    draw_text(screen, small, f"control loop {loop_hz:4.0f} Hz", (x, bottom), DIM)


# --------------------------------------------------------------------------- logging


class Recorder:
    """Writes one CSV row per control cycle: useful to tune the contact thresholds."""

    def __init__(self, path: str):
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        cols = ["t", "mode", "pick"]
        for m in MOTORS:
            cols += [f"{m}.target", f"{m}.pos", f"{m}.load_pct", f"{m}.current_ma", f"{m}.state"]
        self.writer.writerow(cols)
        self.t0 = time.monotonic()

    def write(self, ctrl: Controller, pick: str = "") -> None:
        row = [f"{time.monotonic() - self.t0:.3f}", ctrl.mode, pick]
        for m in MOTORS:
            row += [
                f"{ctrl.target[m]:.2f}",
                f"{ctrl.present[m]:.2f}",
                f"{ctrl.load[m]:.1f}",
                f"{ctrl.current_ma[m]:.0f}",
                ctrl.state(m) or "",
            ]
        self.writer.writerow(row)

    def close(self) -> None:
        self.file.close()


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--port", help=f"follower arm serial port (default: ${PORT_ENV}, else the only USB serial port found)"
    )
    parser.add_argument("--robot-id", default=DEFAULT_ROBOT_ID, help="calibration id of the follower (default SO101)")
    parser.add_argument("--cameras", type=int, nargs="*", help="camera indices to show (default: all found; none: --cameras)")
    parser.add_argument("--cam-width", type=int, default=640, help="requested camera width (default 640)")
    parser.add_argument("--cam-height", type=int, default=480, help="requested camera height (default 480)")
    parser.add_argument("--max-probe", type=int, default=10, help="highest camera index to try when probing")
    parser.add_argument("--no-robot", action="store_true", help="only show the cameras")
    parser.add_argument("--log", metavar="CSV", help="record targets, positions, load and current every cycle")
    parser.add_argument("--overhead", type=int, default=0, help="index of the camera above the board (default 0)")
    parser.add_argument("--claw", type=int, default=1, help="index of the camera on the gripper (default 1)")
    parser.add_argument("--no-pick", action="store_true", help="plain teleop: no pawn picking")
    args = parser.parse_args()

    arm = None
    ctrl = None
    recorder = None
    picker = None
    streams: list[CameraStream] = []
    try:
        if not args.no_robot:
            port = resolve_port(args.port)
            arm = Arm(port, args.robot_id)
            print(f"Connecting to the follower on {port} ...")
            start = arm.connect()
            ctrl = Controller(start, arm.limits, arm.overload)
            print("Connected, torque on, holding the current pose.")
            if args.log:
                recorder = Recorder(args.log)
                print(f"Logging to {args.log}")

        # the overhead camera needs more pixels to see the board's grid well
        sizes = {} if args.no_pick else {args.overhead: (1280, 720)}
        streams = open_cameras(args.cameras, args.cam_width, args.cam_height, args.max_probe, sizes)

        if arm is not None and not args.no_pick:
            from pawn_pick import PawnPicker

            by_index = {s.index: s for s in streams}
            overhead, claw = by_index.get(args.overhead), by_index.get(args.claw)
            if overhead is None:
                print(f"Pawn pick: no overhead camera (index {args.overhead}); see --overhead")
            if claw is None:
                print(f"Pawn pick: no claw camera (index {args.claw}); picks will not line up with it")
            limits = {m: (lo + LIMIT_MARGIN, hi - LIMIT_MARGIN) for m, (lo, hi) in arm.limits.items()}
            picker = PawnPicker(arm, ctrl, overhead, claw, limits)

        pygame.display.init()
        pygame.font.init()
        screen = pygame.display.set_mode((1360, 800), pygame.RESIZABLE)
        pygame.display.set_caption("SO-101 keyboard teleop")
        mono = pygame.font.match_font("menlo,dejavusansmono,consolas,monospace")
        fonts = (pygame.font.Font(mono, 24), pygame.font.Font(mono, 16), pygame.font.Font(mono, 13))
        clock = pygame.time.Clock()
        loop_hz = 0.0
        status = None
        read_failures = 0
        cycle = 0
        running = True

        while running:
            dt = min(clock.tick(LOOP_HZ) / 1000.0, 0.1)
            if dt > 0:
                loop_hz = 0.95 * loop_hz + 0.05 / dt if loop_hz else 1 / dt
            cycle += 1

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    if ctrl is None or ctrl.mode in ("park", "teach"):
                        running = False  # while teaching the arm is limp in your hands: just quit
                    else:
                        ctrl.go_to_start("park")
                elif event.type == pygame.KEYDOWN:
                    if picker is not None and ctrl.mode != "park" and picker.on_key(event.key, pygame):
                        continue
                    if event.key == pygame.K_ESCAPE:
                        if ctrl is None:
                            running = False
                        elif ctrl.mode == "park":  # second ESC: let go right now
                            running = False
                            ctrl.arrived = True
                        else:
                            ctrl.go_to_start("park")
                    elif ctrl is None:
                        continue
                    elif event.key == pygame.K_SPACE:
                        ctrl.go_to_start("return")
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        ctrl.slower()
                    elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                        ctrl.faster()
                    elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER) and not all(ctrl.torque_on.values()):
                        ctrl.present = arm.reenable_torque()
                        ctrl.hold_here()
                        ctrl.torque_on = {m: True for m in MOTORS}
                        ctrl.mode = "manual"

            keys = pygame.key.get_pressed()
            held = {m: int(keys[kp]) - int(keys[km]) for m, kp, km, _, _ in JOINTS}

            if arm is not None:
                try:
                    ctrl.present = arm.read()
                    ctrl.load, ctrl.current_ma = arm.read_effort()
                    register = HEALTH_REGISTERS[cycle % len(HEALTH_REGISTERS)]
                    ctrl.update_health(register, arm.read_register(register))
                    read_failures = 0
                except (ConnectionError, RuntimeError, OSError) as e:
                    read_failures += 1
                    status = (f"motor read failed ({read_failures}): {e}"[:70], ERROR)
                    if read_failures > 60:
                        raise
                if read_failures == 0:
                    if status and status[1] is ERROR:
                        status = None
                    if picker is not None:
                        picker.step(time.monotonic(), dt)
                    ctrl.step(held, dt)
                    if ctrl.mode != "teach":  # torque is off while teaching
                        arm.write(ctrl.target)
                    if recorder:
                        recorder.write(ctrl, picker.task.status if picker and picker.task else "")
                if ctrl.mode == "park":
                    if ctrl.arrived:
                        running = False
                    else:
                        status = ("parking... ESC again: let go now (arm drops)", WARN)
                elif status and status[1] is WARN:
                    status = None

            w, h = screen.get_size()
            panel_w = 430
            camera_area = pygame.Rect(0, 0, w - panel_w, h)
            screen.fill(BG)
            draw_cameras(screen, camera_area, streams, fonts[1], picker.overlays() if picker else None)
            if ctrl is not None:
                messages = (picker.messages() if picker else []) + ctrl.messages()
                draw_messages(screen, camera_area, messages, fonts[1])
            extra = picker.status_lines() if picker else ()
            draw_panel(screen, pygame.Rect(w - panel_w, 0, panel_w, h), fonts, arm, ctrl, held, status, loop_hz, extra)
            pygame.display.flip()

    except KeyboardInterrupt:
        print("\nCtrl+C")
    finally:
        if picker is not None:
            picker.close()
        if arm is not None and arm.connected:
            if ctrl is not None and ctrl.mode == "teach":
                pass  # torque is already off and the arm is in your hands
            elif ctrl is not None and not (ctrl.mode == "park" and ctrl.arrived):
                try:
                    park_blocking(arm, ctrl)
                except Exception as e:  # still release the motors below
                    print(f"Could not return to the startup pose: {e}")
            arm.disconnect()
            print("Motors released.")
        if recorder:
            recorder.close()
        for s in streams:
            s.close()
        pygame.quit()


if __name__ == "__main__":
    main()
