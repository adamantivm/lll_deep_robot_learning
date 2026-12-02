"""Pick up the Quoridor pawn with the SO-101, using the overhead and claw cameras.

Used by so101_keyboard_teleop.py: press C once to calibrate, then P to pick the pawn up.

How a pick works
  1. Overhead camera: find the board's grid and the orange pawn -> its board coordinates.
  2. Calibration (taught once by hand) maps board coordinates to the fingertip position
     that grips a pawn there.
  3. The arm rises, swings over the board, and stops PREGRASP_HEIGHT above the pawn with
     the gripper pointing down and open.
  4. Claw camera: nudge the arm until the pawn shows where it showed during calibration,
     which is when the jaws are right above it. This absorbs the few millimetres to
     centimetres of error left by the arm model and the overhead camera.
  5. Go straight down, close the gripper until it reports gripping, lift LIFT_HEIGHT.

Calibration (press C, then C again to confirm)
  The arm goes limp. For each of TEACH_POINTS placements: put the pawn on a square, bring the
  gripper down over it, squeeze the jaws shut on the pawn with the fingertips touching the board
  (closing centres the pawn between the jaws), press ENTER. The overhead camera saw where the
  pawn was before the arm covered it; the arm's joint angles give where the fingertip is.
  After the last placement you let go: the arm holds itself, rises, and records where the
  pawn appears in the claw camera, plus how it shifts when the arm moves 1 cm each way.
"""

from __future__ import annotations

import csv
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

import pawn_vision as pv
from so101_kinematics import ARM_JOINTS, SO101Kinematics, radial_frame, tool_pose

HERE = os.path.dirname(os.path.abspath(__file__))
CALIBRATION_FILE = os.path.join(HERE, "pawn_pick_calibration.json")
DEBUG_DIR = os.path.join(HERE, "pick_logs")

TEACH_SQUARES = ["b2", "h2", "h6", "b6", "e4"]  # suggested; any spread-out squares in reach work
TEACH_POINTS = len(TEACH_SQUARES)  # the last one also calibrates the claw camera
LET_GO_SECONDS = 3.0

PREGRASP_HEIGHT = 0.05  # m above the grasp height, where the claw camera calibration looks
LOW_HEIGHT = 0.035  # m: second height seen during calibration (gives distance from pawn size)
PREGRASP_HEIGHTS = (0.05, 0.04, 0.03, 0.025)  # tried in turn: lower ones reach further out (6 cm reached little)
MAX_HEIGHT_CORRECTION = 0.015  # m: trust the claw camera's distance estimate this far
ALIGN_STEP = 0.02  # m: go down this much between claw camera alignments
FINAL_ALIGN_HEIGHT = 0.025  # m: last alignment this high; only this last bit is done blind
ALIGN_TILT = 1.5  # deg: only line up lower down where the gripper can point straight down
SERVO_GAIN = 0.8  # fraction of the measured error corrected per step
VIA_HEIGHT = 0.12  # m above the board centre's grasp height, for moving between places
LIFT_HEIGHT = 0.04  # m (about 1.5 inches)
GRASP_ABOVE = 0.004  # m: stop this much above the taught grasp height (fingertips on the board)
LINE_SPEED = 0.03  # m/s for straight moves near the board
GLIDE_SPEED = 30.0  # deg/s for the joint that moves furthest in a joint-space move
LINE_JOINT_SPEED = 60.0  # deg/s: joint rate limit while following a straight line
OPEN_SPEED = 60.0  # %/s gripper
CLOSE_SPEED = 25.0  # %/s gripper: gentle, so a pawn the moving jaw touches first is not knocked over
STABLE_SECONDS = 0.7  # the overhead camera must see the pawn still this long to trust it
SQUARE_SPACING = (0.018, 0.028)  # m per square accepted between taught points (this board: ~2.26 cm)
MAX_TEACH_MISFIT = 0.02  # m: a taught point further than this from the others' fit is redone
MAX_PICK_MISFIT = 25.0  # mm: refuse to pick with a calibration that fits worse than this

PROBE = 0.007  # m: test moves that calibrate the claw camera
SERVO_TOLERANCE = 0.0015  # m: line up this well; the moving jaw pushes the pawn to the fixed one, so it must be close
SERVO_ACCEPT = 0.0025  # m: if it will not get closer than SERVO_TOLERANCE, this is still good enough
SERVO_MAX_STEP = 0.015  # m per correction
SERVO_ITERATIONS = 6
MIN_PIXELS_PER_CM = 4.0  # the claw camera must see the pawn move at least this much

SETTLE_TOLERANCE = 0.4  # deg
SETTLE_TIME = 2.0  # s at most
SETTLE_GAIN = 4.0  # 1/s: integral action against the joints sagging under gravity
BIAS_LIMIT = 5.0  # deg; stays below the contact detector's lead threshold for picks (8)
REACH_TOLERANCE = 0.003  # m: IK position error accepted
TILT_TOLERANCE = 3.0  # deg from vertical accepted
FRESH_DELAY = 0.15  # s: camera frames read this long after the arm stopped show it stopped

OK = (110, 210, 130)
WARN = (255, 176, 64)
ERROR = (255, 96, 96)
INFO = (96, 170, 255)
TEXT = (230, 231, 236)


# --------------------------------------------------------------------------- calibration data


@dataclass
class PickCalibration:
    points: list[dict]  # {"board": [col, row], "tool": [x, y, z], "joints": {...}, "gripper": %}
    affine: np.ndarray  # 3x3: tool xyz = affine @ [col, row, 1]
    residual_mm: list[float]
    roll: float  # wrist_roll (model radians) used for picking
    gripper_open: float  # % to open before going down
    claw: dict | None = None  # target [u, v], jacobian 2x2 px/m, size [w, h], area px
    grip_width: float = 8.0  # gripper % when squeezed shut on the pawn

    @property
    def closed_on_nothing(self) -> float:
        """Gripper % below which closing found nothing: half way to the pawn's width."""
        return max(2.0, 0.5 * self.grip_width)

    def grasp_point(self, col: float, row: float) -> np.ndarray:
        return self.affine @ np.array([col, row, 1.0])

    @staticmethod
    def fit(points: list[dict]) -> tuple[np.ndarray, list[float]]:
        X = np.array([[p["board"][0], p["board"][1], 1.0] for p in points])
        Y = np.array([p["tool"] for p in points])
        A, *_ = np.linalg.lstsq(X, Y, rcond=None)
        resid = np.linalg.norm(X @ A - Y, axis=1) * 1000
        return A.T, [float(r) for r in resid]

    @classmethod
    def from_points(cls, points: list[dict]) -> PickCalibration:
        affine, resid = cls.fit(points)
        rolls = [p["q"][4] for p in points]
        grip = float(np.median([p["gripper"] for p in points]))
        return cls(
            points=points,
            affine=affine,
            residual_mm=resid,
            roll=float(np.median(rolls)),
            gripper_open=float(min(70.0, max(35.0, grip + 25.0))),  # taught closed on the pawn
            grip_width=grip,
        )

    def save(self, path: str = CALIBRATION_FILE) -> None:
        data = {
            "points": self.points,
            "affine": self.affine.tolist(),
            "residual_mm": self.residual_mm,
            "roll": self.roll,
            "gripper_open": self.gripper_open,
            "grip_width": self.grip_width,
            "claw": self.claw,
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str = CALIBRATION_FILE) -> PickCalibration | None:
        if not os.path.exists(path):
            return None
        with open(path) as f:
            d = json.load(f)
        return cls(
            points=d["points"],
            affine=np.array(d["affine"]),
            residual_mm=d["residual_mm"],
            roll=d["roll"],
            gripper_open=d["gripper_open"],
            claw=d.get("claw"),
            grip_width=d.get("grip_width", 8.0),
        )


class ClawModel:
    """What calibration learned about the claw camera, as a function of distance to the pawn.

    With the gripper right above the pawn at two heights, the pawn's apparent radius r and its
    pixel position t were recorded. r is proportional to 1/Z (Z: camera-to-pawn distance), so
    the two radii give Z; t moves as a + b/Z; the pixel shift per metre of arm motion scales as 1/Z.
    """

    def __init__(self, claw: dict):
        self.size = claw["size"]
        self.height = claw["height"]  # fingertip height above the grasp height at the first view
        self.target = np.array(claw["target"])
        self.jacobian = np.array(claw["jacobian"])
        self.radius = claw.get("radius")
        self.distance = claw.get("distance")  # Z at the first view, None if not measured
        if self.distance:
            z1, z2 = self.distance, self.distance - (self.height - claw["height_low"])
            t1, t2 = self.target, np.array(claw["target_low"])
            self.b = (t1 - t2) / (1 / z1 - 1 / z2)
            self.a = t1 - self.b / z1

    @property
    def knows_distance(self) -> bool:
        return bool(self.distance)

    def distance_at(self, height: float) -> float:
        return self.distance - (self.height - height)

    def distance_from_radius(self, radius: float) -> float:
        return self.distance * self.radius / radius

    def target_at(self, z: float) -> np.ndarray:
        return self.a + self.b / z if self.knows_distance else self.target

    def jacobian_at(self, z: float) -> np.ndarray:
        return self.jacobian * (self.distance / z) if self.knows_distance else self.jacobian


# --------------------------------------------------------------------------- vision thread


@dataclass
class OverheadView:
    time: float  # when the frame was read
    frame: np.ndarray
    board: pv.Board | None
    pawn: pv.Pawn | None
    where: tuple[float, float] | None
    reason: str


@dataclass
class ClawView:
    time: float
    frame: np.ndarray
    pawn: pv.Pawn | None
    candidates: list[pv.Pawn]
    size: tuple[int, int]


class VisionWorker:
    """Looks for the board and pawn in the newest frames, off the control loop's thread."""

    def __init__(self, overhead, claw):
        self.overhead_stream = overhead
        self.claw_stream = claw
        self.overhead: OverheadView | None = None
        self.claw: ClawView | None = None
        self.claw_expect: dict | None = None  # calibration's claw data, to pick the right blob
        self.sighting: tuple | None = None  # (where, time, area, view) of the pawn standing still
        self._recent: deque[OverheadView] = deque()
        self._board: pv.Board | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="pawn-vision", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        last_o = last_c = 0.0
        while not self._stop.is_set():
            worked = False
            if self.overhead_stream is not None:
                frame, t = self.overhead_stream.latest_stamped()
                if t > last_o and time.monotonic() - last_o > 0.12:
                    last_o = t
                    worked = True
                    self._look_overhead(frame, t)
            if self.claw_stream is not None:
                frame, t = self.claw_stream.latest_stamped()
                if t > last_c and time.monotonic() - last_c > 0.06:
                    last_c = t
                    worked = True
                    self._look_claw(frame, t)
            if not worked:
                time.sleep(0.01)

    def _look_overhead(self, frame, t) -> None:
        near = self.sighting[0] if self.sighting else None
        try:
            board, pawn, where, reason = pv.locate_pawn_on_board(frame, self._board, near)
        except cv2.error as e:
            board, pawn, where, reason = None, None, None, f"vision error: {e}"
        if board is not None:
            self._board = board
        view = OverheadView(t, frame, board, pawn, where, reason)
        self.overhead = view
        # Trust a sighting only once the pawn has stayed put for STABLE_SECONDS: a hand holding
        # the arm moves about, the pawn does not.
        self._recent.append(view)
        while self._recent and t - self._recent[0].time > 3 * STABLE_SECONDS:
            self._recent.popleft()
        if where is None:
            return
        window = [v for v in self._recent if t - v.time <= STABLE_SECONDS]
        if (
            len(window) >= 3
            and t - window[0].time >= 0.7 * STABLE_SECONDS
            and all(v.where is not None and math.dist(v.where, where) < 0.2 for v in window)
        ):
            self.sighting = (where, t, pawn.area, view)

    def _look_claw(self, frame, t) -> None:
        h, w = frame.shape[:2]
        try:
            candidates = pv.find_pawns(frame, min_area=0.001 * w * h, **pv.CLAW_PAWN)
        except cv2.error:
            candidates = []
        self.claw = ClawView(t, frame, choose_claw_pawn(candidates, self.claw_expect, (w, h)), candidates, (w, h))

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


def choose_claw_pawn(candidates: list[pv.Pawn], expect: dict | None, size: tuple[int, int]) -> pv.Pawn | None:
    """The blob most like the pawn seen during calibration (size, and closeness to the target)."""
    if not candidates:
        return None
    if not expect:
        return candidates[0]
    scale = expect["size"][0] / size[0]
    tu, tv = expect["target"]

    def cost(p: pv.Pawn) -> float:
        area_ratio = abs(math.log(max(p.area * scale * scale, 1) / max(expect["area"], 1)))
        dist = math.hypot(p.u * scale - tu, p.v * scale - tv) / expect["size"][0]
        return area_ratio + 2 * dist

    return min(candidates, key=cost)


# --------------------------------------------------------------------------- tasks


class TaskFailed(Exception):
    pass


class Task:
    """A motion sequence written as a generator: each `yield` lets one control cycle pass."""

    title = "task"

    def __init__(self, picker: PawnPicker):
        self.p = picker
        self.status = "starting"
        self.state = "running"  # running, done, failed
        self.bias = {m: 0.0 for m in ARM_JOINTS}  # integral correction against gravity sag
        self._gen = self.run()

    def run(self):
        yield

    def step(self) -> None:
        if self.state != "running":
            return
        ctrl = self.p.ctrl
        if ctrl.mode != "task":
            self.state = "failed"
            self.status = "stopped (a key was pressed)" if ctrl.mode == "manual" else "stopped"
            return
        try:
            next(self._gen)
        except StopIteration:
            self.state = "done"
            ctrl.mode = "manual"
        except TaskFailed as e:
            self.state = "failed"
            self.status = str(e)
            ctrl.hold_here()
            ctrl.mode = "manual"

    # ---- helpers

    @property
    def now(self) -> float:
        return self.p.now

    def present_q(self) -> np.ndarray:
        return self.p.kin.to_q(self.p.ctrl.present)

    def tool_now(self) -> np.ndarray:
        """Where the fingertip really is, from the joint sensors."""
        return tool_pose(self.present_q())[0]

    def joint_goal(self, q: np.ndarray) -> dict[str, float]:
        joints = self.p.kin.to_joints(q)
        out = {}
        for m in ARM_JOINTS:
            lo, hi = self.p.limits[m]
            out[m] = min(max(joints[m] + self.bias[m], lo), hi)
        return out

    def check_reach(self, err: float, tilt: float, what: str) -> None:
        if err > REACH_TOLERANCE or tilt > TILT_TOLERANCE:
            raise TaskFailed(f"{what} is out of reach from above (off by {err * 1000:.0f} mm, tilted {tilt:.0f}°)")

    def check_blocked(self, what: str) -> None:
        blocked = [m for m in ARM_JOINTS if self.p.ctrl.state(m) == "blocked"]
        if blocked:
            raise TaskFailed(f"{', '.join(blocked)} blocked while {what}: stopped")

    def glide(self, q: np.ndarray, gripper: float | None = None, speed: float = GLIDE_SPEED, what: str = "moving", timeout: float = 10.0):
        """Joint-space move, all joints arriving together."""
        goal = self.joint_goal(q)
        if gripper is not None:
            goal["gripper"] = gripper
        self.p.ctrl.move_to(goal, speed, OPEN_SPEED, coordinated=True)
        start = self.now
        while True:
            yield
            self.check_blocked(what)
            if self.p.ctrl.arrived:
                return
            if self.now - start > timeout:
                raise TaskFailed(f"{what}: took too long")

    def settle(self, q: np.ndarray, stop_on_contact: bool = False):
        """Hold q until the joints really are there.

        Under their own weight the joints sag, and when moving slowly they stick until the
        error is large enough, so they stop short of their targets. An integral correction
        (self.bias) pushes each one the rest of the way.
        """
        want = self.p.kin.to_joints(q)
        start = self.now
        while self.now - start < SETTLE_TIME:
            if any(self.p.ctrl.state(m) == "blocked" for m in ARM_JOINTS):
                if not stop_on_contact:
                    self.check_blocked("settling")
                self.p.ctrl.set_goal({m: self.p.ctrl.present[m] + self.bias[m] for m in ARM_JOINTS})
                break
            err = {m: want[m] - self.p.ctrl.present[m] for m in ARM_JOINTS}
            if max(abs(e) for e in err.values()) < SETTLE_TOLERANCE:
                break
            for m in ARM_JOINTS:
                self.bias[m] = min(max(self.bias[m] + SETTLE_GAIN * err[m] * self.p.dt, -BIAS_LIMIT), BIAS_LIMIT)
            self.p.ctrl.set_goal(self.joint_goal(q))
            yield
        self.settled_at = self.now

    def line(
        self,
        start: np.ndarray,
        end: np.ndarray,
        q_seed: np.ndarray,
        speed: float = LINE_SPEED,
        stop_on_contact: bool = False,
        what: str = "moving",
        keep_tilt: bool = False,
    ):
        """Move the fingertip along a straight line, pointing down (or, with keep_tilt, turning the
        gripper as little as possible). Returns (q, hit_something)."""
        ctrl, kin = self.p.ctrl, self.p.kin
        length = float(np.linalg.norm(end - start))
        duration = max(length / speed, 0.05)
        q = q_seed
        t0 = self.now
        first = True
        while True:
            s = min(1.0, (self.now - t0) / duration)
            if keep_tilt:
                q, err, tilt = kin.ik(start + s * (end - start), q, tilt_weight=0.0)
                tilt = 0.0
            else:
                q, err, tilt = kin.ik(start + s * (end - start), q, self.p.calibration.roll)
            self.check_reach(err, tilt, "a point on the way")
            goal = self.joint_goal(q)
            if first:
                ctrl.move_to(goal, LINE_JOINT_SPEED, OPEN_SPEED, coordinated=False)
                first = False
            else:
                ctrl.set_goal(goal)
            yield
            if stop_on_contact and any(ctrl.state(m) == "blocked" for m in ARM_JOINTS):
                # stay here, keeping the correction for sag (else the arm would sink or rise)
                ctrl.set_goal({m: ctrl.present[m] + self.bias[m] for m in ARM_JOINTS})
                return q, True
            if not stop_on_contact:
                self.check_blocked(what)
            if s >= 1.0 and ctrl.arrived:
                return q, False
            if self.now - t0 > duration + 4.0:
                raise TaskFailed(f"{what}: took too long")

    def overhead_after(self, t: float, timeout: float = 3.0):
        start = self.now
        while True:
            view = self.p.vision.overhead
            if view is not None and view.time > t:
                return view
            if self.now - start > timeout:
                raise TaskFailed("no new picture from the overhead camera")
            yield

    def claw_after(self, t: float, timeout: float = 3.0):
        start = self.now
        while True:
            view = self.p.vision.claw
            if view is not None and view.time > t:
                return view
            if self.now - start > timeout:
                raise TaskFailed("no new picture from the claw camera")
            yield

    def claw_look(self, frames: int = 3, timeout: float = 3.0):
        """Median pawn (u, v, radius) over a few claw frames taken after the arm settled."""
        after = self.settled_at + FRESH_DELAY
        found, view = [], None
        start = self.now
        while len(found) < frames:
            v = self.p.vision.claw
            if v is not None and v.time > after:
                after, view = v.time, v
                if v.pawn is not None and not v.pawn.clipped:
                    found.append((v.pawn.u, v.pawn.v, v.pawn.radius))
                elif self.now - start > 1.0:
                    break
            if self.now - start > timeout:
                if view is None:
                    raise TaskFailed("no new picture from the claw camera")
                break
            yield
        pawn = np.median(np.array(found), axis=0) if len(found) >= max(1, frames // 2 + 1) else None
        return {"pawn": pawn, "view": view}

    def wait_gripper(self, timeout: float = 4.0):
        """Close the gripper. Returns True once it grips something, False if it closed on nothing."""
        ctrl = self.p.ctrl
        ctrl.move_to({"gripper": 0.0}, LINE_JOINT_SPEED, CLOSE_SPEED, coordinated=False)
        start = self.now
        while True:
            yield
            if ctrl.state("gripper") == "gripping":
                return True
            if ctrl.present["gripper"] < self.p.calibration.closed_on_nothing:
                return False
            if self.now - start > timeout:
                return False


class ClawCalibrationTask(Task):
    """After the last taught placement: rise, see where the pawn is in the claw camera, probe.

    Geometry comes from the joint sensors (where the arm really went), not from the commands,
    since a slow, loaded arm stops a little short or long of where it was sent.
    """

    title = "claw camera calibration"

    def run(self):
        p, kin = self.p, self.p.kin
        cal = p.calibration
        q0 = self.present_q()  # where your hands held it when the motors came on
        cal.roll = float(q0[4])  # pick with the wrist turned as it was for this placement
        start, _ = tool_pose(q0)
        t0 = self.now
        while self.now - t0 < LET_GO_SECONDS:
            self.status = f"motors on: let go now (starting in {LET_GO_SECONDS - (self.now - t0):.0f} s)"
            yield
        self.status = "steadying the arm"
        yield from self.settle(q0)
        self.status = "opening the gripper"
        self.p.ctrl.move_to({"gripper": cal.gripper_open}, GLIDE_SPEED, 30.0, coordinated=False)
        while not self.p.ctrl.arrived:
            yield
        above = start + [0, 0, PREGRASP_HEIGHT]
        low = start + [0, 0, LOW_HEIGHT]
        self.status = "rising to look at the pawn"
        clear = start + [0, 0, 0.015]  # first clear the pawn without turning the gripper
        q_clear, _ = yield from self.line(start, clear, q0, speed=0.015, what="rising", keep_tilt=True)
        q_low, _ = yield from self.line(clear, low, q_clear, speed=0.02, what="rising")
        yield from self.settle(q_low)
        seen_low = yield from self.claw_look()
        at_low = self.tool_now()
        q, _ = yield from self.line(low, above, q_low, speed=0.02, what="rising")
        yield from self.settle(q)
        seen = yield from self.claw_look()
        at_above = self.tool_now()
        p.save_debug("claw_calibration", seen["view"])
        if seen["pawn"] is None:
            raise TaskFailed("the claw camera does not see the pawn from above (board part is saved)")

        frame = radial_frame(above)
        moves = np.zeros((2, 2))  # actual fingertip moves (radial, tangential), one per column
        shifts = np.zeros((2, 2))  # pawn's pixel shifts they caused
        for k, name in enumerate(("outwards", "sideways")):
            for sign in (1, -1):  # if the pawn leaves the picture one way, try the other
                self.status = f"test move {k + 1}/2: {PROBE * 1000:.0f} mm {name}{'' if sign > 0 else ', other way'}"
                moved = above.copy()
                moved[:2] += frame[:, k] * PROBE * sign
                q1, err, tilt = kin.ik(moved, q, cal.roll)
                if err > REACH_TOLERANCE or tilt > TILT_TOLERANCE:
                    continue
                yield from self.glide(q1, speed=10.0, what="test move")
                yield from self.settle(q1)
                moved_seen = yield from self.claw_look()
                if moved_seen["pawn"] is not None:
                    moves[:, k] = frame.T @ (self.tool_now() - at_above)[:2]
                    shifts[:, k] = moved_seen["pawn"][:2] - seen["pawn"][:2]
                yield from self.glide(q, speed=10.0, what="test move")
                yield from self.settle(q)
                if moved_seen["pawn"] is not None:
                    break
            else:
                raise TaskFailed(f"the pawn left the claw camera's picture when moving {name}, either way")
        if abs(np.linalg.det(moves)) < (0.4 * PROBE) ** 2:
            raise TaskFailed(f"the arm hardly moved during the test moves ({np.round(moves * 1000, 1).tolist()} mm)")
        jac = shifts @ np.linalg.inv(moves)
        px_per_cm = np.linalg.norm(jac, axis=0) / 100
        if px_per_cm.min() < MIN_PIXELS_PER_CM or abs(np.linalg.det(jac)) < (MIN_PIXELS_PER_CM * 100) ** 2 * 0.3:
            raise TaskFailed(f"the claw camera barely saw the pawn move ({px_per_cm.min():.1f} px/cm)")

        # where the pawn would have shown had the fingertip been exactly above the placement
        r1 = seen["pawn"][2]
        target = seen["pawn"][:2] - jac @ (frame.T @ (at_above - start)[:2])
        w, h = seen["view"].size
        claw = {
            "target": target.tolist(),
            "jacobian": jac.tolist(),
            "size": [w, h],
            "area": float(np.pi * r1**2),
            "radius": float(r1),
            "height": float(at_above[2] - start[2]),
        }
        # distance from the change in apparent size between the two heights
        rise = float(at_above[2] - at_low[2])
        if seen_low["pawn"] is not None and seen_low["pawn"][2] > 1.08 * r1 and rise > 0.005:
            r2 = seen_low["pawn"][2]
            target_low = seen_low["pawn"][:2] - (r2 / r1) * jac @ (frame.T @ (at_low - start)[:2])
            claw.update(
                target_low=target_low.tolist(),
                height_low=float(at_low[2] - start[2]),
                radius_low=float(r2),
                distance=float(r2 * rise / (r2 - r1)),
            )
            note = f", pawn {claw['distance'] * 100:.0f} cm from the camera"
        else:
            note = ", could not measure distance (height not corrected)"
        cal.claw = claw
        cal.save()
        p.vision.claw_expect = cal.claw
        self.status = f"saved ({px_per_cm[0]:.0f}/{px_per_cm[1]:.0f} px/cm{note}). P picks the pawn up"


class PickTask(Task):
    title = "pick"

    def run(self):
        p, ctrl, kin, cal = self.p, self.p.ctrl, self.p.kin, self.p.calibration
        claw = ClawModel(cal.claw) if cal.claw else None
        self.status = "looking for the pawn"
        view = yield from self.overhead_after(self.now)
        p.save_debug("pick_overhead", view)
        if view.pawn is None:
            raise TaskFailed(f"overhead camera: {view.reason}")
        col, row = view.where
        square = pv.square_name(col, row)
        grasp = cal.grasp_point(col, row) + [0, 0, GRASP_ABOVE]
        q_now = self.present_q()

        # highest viewing height that the arm reaches pointing straight down (lower reaches further)
        for height in PREGRASP_HEIGHTS:
            above = grasp + [0, 0, height]
            q_above, err, tilt = kin.ik_any(above, q_now, cal.roll)
            if err <= REACH_TOLERANCE and tilt <= TILT_TOLERANCE:
                break
        self.check_reach(err, tilt, f"the pawn on {square}")
        for z in (0.0, LIFT_HEIGHT):
            _, err, tilt = kin.ik(grasp + [0, 0, z], q_above, cal.roll)
            self.check_reach(err, tilt, f"the pawn on {square}")

        # out of the way: up in place, then over the board, then above the pawn
        via = cal.grasp_point(4, 4) + [0, 0, VIA_HEIGHT]
        q_via, err, _ = kin.ik(via, q_above, cal.roll, tilt_weight=0.02)
        if err > 0.01:
            q_via = q_above
        here, _ = tool_pose(q_now)
        if here[2] < via[2] - 0.02:
            self.status = f"pawn on {square}: rising"
            q_up = q_now.copy()
            q_up[1:4] = q_via[1:4]
            yield from self.glide(q_up, what="rising")
        self.status = f"pawn on {square}: moving above it"
        yield from self.glide(q_via, gripper=cal.gripper_open, what="moving over the board")
        yield from self.glide(q_above, gripper=cal.gripper_open, what="moving above the pawn")
        yield from self.settle(q_above)

        drop = height  # how far down the fingertips go
        # the claw camera can line up at any height once it knows the pawn's distance; otherwise
        # only at the height it was calibrated at
        if claw is not None and (claw.knows_distance or abs(height - claw.height) < 0.005):
            above, q_above, drop = yield from self.line_up(claw, above, q_above, height)
        else:
            self.status = "going down without the claw camera (no calibration for this height)"

        self.status = "going down"
        bottom = above - [0, 0, drop]
        q, hit = yield from self.line(above, bottom, q_above, stop_on_contact=True, what="going down")
        if not hit:
            self.status = "reaching the bottom"
            yield from self.settle(q, stop_on_contact=True)
        tip, _ = tool_pose(self.present_q())
        taught = cal.grasp_point(col, row)[2]
        height_mm = (tip[2] - taught) * 1000
        self.status = f"closing the gripper ({height_mm:+.0f} mm from the taught height)"
        gripped = yield from self.wait_gripper()
        if not gripped:
            self.status = "missed: opening and going back up"
            ctrl.move_to({"gripper": cal.gripper_open}, LINE_JOINT_SPEED, OPEN_SPEED, coordinated=False)
            yield from self.line(bottom, above, self.present_q(), what="going back up")
            raise TaskFailed(
                f"the gripper closed on nothing at {height_mm:+.0f} mm from the taught height"
                f"{' (stopped by contact)' if hit else ''}"
            )
        self.status = "lifting"
        top = bottom + [0, 0, LIFT_HEIGHT]
        yield from self.line(bottom, top, q, what="lifting")
        if ctrl.state("gripper") != "gripping":
            raise TaskFailed("lost the pawn while lifting")
        self.status = f"holding the pawn from {square}, {LIFT_HEIGHT * 100:.0f} cm up (Y opens the gripper)"

    def line_up(self, claw: ClawModel, above: np.ndarray, q: np.ndarray, height: float):
        """Claw camera: line up above the pawn, then go down in steps, lining up again each time.

        The arm model's "straight down" drifts a little sideways on the real arm (most when it
        is stretched out), so the camera re-checks every ALIGN_STEP. Returns the position, its
        joint angles, and how far the fingertips still have to go down.
        """
        pos, h = above, height
        first = True
        while True:
            result = yield from self.align(claw, pos, q, h, required=first)
            if result is None:  # lost sight of it lower down: go on from the last check
                return pos, q, h
            pos, q, remaining = result
            first = False
            if not claw.knows_distance or h <= FINAL_ALIGN_HEIGHT + 1e-6:
                return pos, q, remaining
            h_next = max(FINAL_ALIGN_HEIGHT, h - ALIGN_STEP)
            lower = pos - [0, 0, remaining - h_next]
            _, _, tilt = self.p.kin.ik(lower, q, self.p.calibration.roll)
            if tilt > ALIGN_TILT:  # near the edge of reach: the camera would look askew
                return pos, q, remaining
            self.status = f"going down to {h_next * 100:.1f} cm"
            q, hit = yield from self.line(pos, lower, q, stop_on_contact=True, what="going down")
            if hit:
                return lower, q, 0.0
            yield from self.settle(q)
            pos, h = lower, h_next

    def align(self, claw: ClawModel, above: np.ndarray, q: np.ndarray, height: float, required: bool):
        """Move sideways until the pawn shows where it should at this height.

        The pixels-per-metre matrix from calibration is refined after every move (Broyden's
        update), since it changes with the arm's pose. Returns (position, joint angles,
        fingertip height left to go down). If the pawn is not visible, or lining up does not
        converge, a lower (not `required`) stage returns its best result, or None if it never
        saw the pawn.
        """
        p, kin = self.p, self.p.kin
        width = claw.size[0]
        expected = claw.distance_at(height) if claw.knows_distance else None
        jac = None
        best = None
        last = None  # (pixel, move) of the previous step
        for i in range(SERVO_ITERATIONS):
            self.status = f"lining up with the claw camera at {height * 100:.1f} cm ({i + 1})"
            seen = yield from self.claw_look()
            p.save_debug(f"pick_claw_{height * 1000:.0f}mm_{i + 1}", seen["view"])
            if seen["pawn"] is None:
                if required:
                    raise TaskFailed("the claw camera does not see the pawn")
                return best[1:] if best else None
            vw, vh = seen["view"].size
            if abs(vw / vh - claw.size[0] / claw.size[1]) > 0.01:
                raise TaskFailed(f"claw camera now sends {vw}x{vh}, calibrated at {claw.size[0]}x{claw.size[1]}: press C to recalibrate")
            scale = width / vw
            u, v, r = seen["pawn"] * scale
            pixel = np.array([u, v])
            z = expected
            if expected is not None:
                z = min(max(claw.distance_from_radius(r), expected - MAX_HEIGHT_CORRECTION), expected + MAX_HEIGHT_CORRECTION)
            remaining = height + (z - expected if expected is not None else 0.0)
            error = pixel - (claw.target_at(z) if z else claw.target)
            if jac is None:
                jac = claw.jacobian_at(z) if z else claw.jacobian.copy()
            elif last is not None:  # Broyden: make jac explain the pixel change the last move caused
                dp, dx = pixel - last[0], last[1]
                jac = jac + np.outer(dp - jac @ dx, dx) / float(dx @ dx)
            offset = np.linalg.solve(jac, -error)  # how far (m) the fingertip is from lined up
            miss = float(np.linalg.norm(offset))
            self.status = f"lining up with the claw camera at {height * 100:.1f} cm ({i + 1}): {miss * 1000:.1f} mm off"
            if best is None or miss < best[0]:
                best = (miss, above, q, remaining)
            if miss < SERVO_TOLERANCE:
                return above, q, remaining
            move = SERVO_GAIN * offset
            n = np.linalg.norm(move)
            if n > SERVO_MAX_STEP:
                move *= SERVO_MAX_STEP / n
            frame = radial_frame(above)
            before = self.tool_now()
            above = above.copy()
            above[:2] += frame @ move
            q, err, tilt = kin.ik(above, q, self.p.calibration.roll)
            self.check_reach(err, tilt, "the lined-up position")
            yield from self.glide(q, speed=12.0, what="lining up")
            yield from self.settle(q)
            actual = frame.T @ (self.tool_now() - before)[:2]  # what the arm really did
            last = (pixel, actual if np.linalg.norm(actual) > 0.3 * np.linalg.norm(move) else move)
        if best is not None and (not required or best[0] < SERVO_ACCEPT):
            _, above, q, remaining = best
            yield from self.glide(q, speed=12.0, what="lining up")
            yield from self.settle(q)
            return above, q, remaining
        raise TaskFailed(f"could not line up with the pawn in the claw camera (best {best[0] * 1000:.1f} mm off)" if best else "could not line up")


# --------------------------------------------------------------------------- the part the teleop program talks to


class PawnPicker:
    """Calibration and picking, driven by the teleop loop (keys, one step per cycle, drawing)."""

    def __init__(self, arm, ctrl, overhead, claw, limits_deg: dict[str, tuple[float, float]]):
        self.arm = arm
        self.ctrl = ctrl
        self.overhead_index = overhead.index if overhead else None
        self.claw_index = claw.index if claw else None
        self.limits = limits_deg
        self.kin = SO101Kinematics(arm.robot.calibration, limits_deg)
        self.vision = VisionWorker(overhead, claw)
        self.calibration = PickCalibration.load()
        if self.calibration and self.calibration.claw:
            self.vision.claw_expect = self.calibration.claw
        self.task: Task | None = None
        self._trace: list = []
        self._trace_start = 0.0
        self.teach: str | None = None  # None, "confirm", "points", "letgo"
        self.points: list[dict] = []
        self.letgo_at = 0.0
        self.note: tuple[str, tuple[int, int, int]] | None = None
        self.now = time.monotonic()
        self.dt = 0.0

    # ---- state

    @property
    def teaching(self) -> bool:
        return self.teach in ("points", "claw_point", "letgo")

    @property
    def busy(self) -> bool:
        return self.teach is not None or (self.task is not None and self.task.state == "running")

    # ---- keys

    def on_key(self, key: int, pygame) -> bool:
        """Handle a key press. Returns True when the key was used here."""
        if self.teach in ("confirm", "confirm_claw"):
            if key == pygame.K_c and self.teach == "confirm":
                self._start_teaching("points")
            elif key == pygame.K_k and self.teach == "confirm_claw":
                self._start_teaching("claw_point")
            else:
                self.teach = None
                self.note = ("calibration cancelled", WARN)
            return True
        if self.teaching:
            if key == pygame.K_ESCAPE:
                self._stop_teaching("calibration stopped; the arm holds itself again")
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.teach == "points":
                self._record_point()
            elif key in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.teach == "claw_point":
                self._record_claw_point()
            elif key == pygame.K_BACKSPACE and self.teach == "points" and self.points:
                self.points.pop()
                self.note = (f"removed point {len(self.points) + 1}", WARN)
            return True
        if key == pygame.K_c:
            if self.busy or self.ctrl.mode != "manual":
                self.note = ("finish what the arm is doing first", WARN)
            elif self.overhead_index is None:
                self.note = ("no overhead camera: cannot calibrate (see --overhead)", ERROR)
            else:
                self.teach = "confirm"
            return True
        if key == pygame.K_k:
            if self.busy or self.ctrl.mode != "manual":
                self.note = ("finish what the arm is doing first", WARN)
            elif self.calibration is None or max(self.calibration.residual_mm) > MAX_PICK_MISFIT:
                self.note = ("calibrate the board first: press C", WARN)
            elif self.claw_index is None:
                self.note = ("no claw camera (see --claw)", ERROR)
            else:
                self.teach = "confirm_claw"
            return True
        if key == pygame.K_p:
            self._start_pick()
            return True
        return False

    def _start_pick(self) -> None:
        if self.busy:
            self.note = ("already busy", WARN)
        elif self.calibration is None:
            self.note = ("calibrate first: press C", WARN)
        elif max(self.calibration.residual_mm) > MAX_PICK_MISFIT:
            self.note = ("the saved calibration does not fit (points disagree): press C to redo it", ERROR)
        elif self.ctrl.mode != "manual":
            self.note = ("wait until the arm has finished moving", WARN)
        elif not all(self.ctrl.torque_on.values()):
            self.note = ("torque is off on some joint: ENTER turns it back on", ERROR)
        else:
            self.note = None
            self.ctrl.hold_here()
            self.ctrl.mode = "task"
            self._begin(PickTask(self))

    def _start_teaching(self, stage: str) -> None:
        self.arm.release_torque()
        self.ctrl.mode = "teach"
        self.teach = stage
        self.points = []
        self.note = None

    def _stop_teaching(self, note: str) -> None:
        self.ctrl.present = self.arm.reenable_torque()
        self.ctrl.hold_here()
        self.ctrl.torque_on = {m: True for m in self.ctrl.torque_on}
        self.ctrl.mode = "manual"
        self.teach = None
        self.note = (note, WARN)

    def _claw_step_reachable(self, q: np.ndarray, tool: np.ndarray) -> bool:
        """Can the arm rise straight up from here, pointing down, as the claw camera step does?"""
        for height in (LOW_HEIGHT, PREGRASP_HEIGHT):
            _, err, tilt = self.kin.ik(tool + [0, 0, height], q, q[4])
            if err > REACH_TOLERANCE or tilt > TILT_TOLERANCE:
                return False
        return True

    def _record_claw_point(self) -> None:
        """K: only the claw camera step, keeping the board calibration."""
        q = self.kin.to_q({m: self.ctrl.present[m] for m in ARM_JOINTS})
        tool, _ = tool_pose(q)
        if not self._claw_step_reachable(q, tool):
            self.note = ("too far out for the claw camera step: put the pawn nearer the robot (like e3) and retry", ERROR)
            return
        self.calibration.claw = None
        self.vision.claw_expect = None
        self.note = None
        self.teach = "letgo"
        self.letgo_at = self.now + LET_GO_SECONDS

    def _record_point(self) -> None:
        sighting = self.vision.sighting
        if sighting is None or self.now - sighting[1] > 60:
            self.note = ("the overhead camera has not seen the pawn standing still: show it the pawn first", ERROR)
            return
        where, _, _, seen = sighting
        square = pv.square_name(*where)
        for i, other in enumerate(self.points):
            if math.dist(other["board"], where) < 1.5:
                self.note = (f"the camera still sees the pawn near point {i + 1} ({other['square']}): move it further", ERROR)
                return
        joints = {m: self.ctrl.present[m] for m in ARM_JOINTS}
        q = self.kin.to_q(joints)
        tool, pointing = tool_pose(q)
        n = len(self.points) + 1
        self.save_debug(f"teach_{n}_pawn_seen", seen)
        if self.vision.overhead is not None:
            self.save_debug(f"teach_{n}_enter", self.vision.overhead)

        problem = self._misfit(where, tool)
        if problem:
            self.note = (f"not recorded: the camera saw the pawn on {square}, but {problem}. Check the label, retry", ERROR)
            return
        if n == TEACH_POINTS and self.claw_index is not None and not self._claw_step_reachable(q, tool):
            self.note = ("too far out for the claw camera step: put the pawn nearer the robot (like e3) and retry", ERROR)
            return
        self.points.append(
            {
                "board": [float(where[0]), float(where[1])],
                "square": square,
                "tool": tool.tolist(),
                "q": q.tolist(),
                "joints": joints,
                "gripper": float(self.ctrl.present["gripper"]),
                "tilt_deg": float(math.degrees(math.acos(max(-1, min(1, -pointing[2]))))),
            }
        )
        if n < TEACH_POINTS:
            self.note = (f"point {n} recorded: pawn on {square}", OK)
            return
        cal = PickCalibration.from_points(self.points)
        worst = int(np.argmax(cal.residual_mm))
        if cal.residual_mm[worst] > MAX_TEACH_MISFIT * 1000:
            bad = self.points.pop(worst)
            self.note = (f"point {worst + 1} ({bad['square']}) does not fit the others: place it again", ERROR)
            return
        cal.save()
        self.calibration = cal
        self.vision.claw_expect = None
        self.note = (f"board calibration saved (worst point off by {cal.residual_mm[worst]:.0f} mm)", OK)
        if self.claw_index is None:
            self._stop_teaching("board calibration saved; no claw camera to calibrate")
            return
        self.teach = "letgo"
        self.letgo_at = self.now + LET_GO_SECONDS

    def _misfit(self, where: tuple[float, float], tool: np.ndarray) -> str | None:
        """Why this placement disagrees with the earlier ones, or None.

        The arm's fingertip positions must be spaced like the squares the camera saw: the same
        number of centimetres per square between every pair of points (about 2.3 for this board).
        """
        ratios = []
        for p in self.points:
            squares = math.dist(p["board"], where)
            if squares >= 2:
                ratios.append(float(np.linalg.norm(np.array(p["tool"][:2]) - tool[:2])) / squares)
        if not ratios:
            return None
        known = []
        for i, a in enumerate(self.points):
            for b in self.points[i + 1 :]:
                squares = math.dist(a["board"], b["board"])
                if squares >= 2:
                    known.append(float(np.linalg.norm(np.array(a["tool"][:2]) - np.array(b["tool"][:2]))) / squares)
        for r in ratios:
            if not SQUARE_SPACING[0] <= r <= SQUARE_SPACING[1]:
                return f"the gripper is {r * 100:.1f} cm per square from an earlier point (the board has about 2.3)"
            if known and abs(r / float(np.median(known)) - 1) > 0.25:
                return f"the spacing to the earlier points does not match ({r * 100:.1f} vs {np.median(known) * 100:.1f} cm per square)"
        return None

    # ---- every control cycle (before Controller.step)

    def step(self, now: float, dt: float) -> None:
        self.now, self.dt = now, dt
        if self.teach == "letgo" and now >= self.letgo_at:
            self.ctrl.present = self.arm.reenable_torque()
            self.ctrl.hold_here()
            self.ctrl.torque_on = {m: True for m in self.ctrl.torque_on}
            self.teach = None
            self.ctrl.mode = "task"
            self._begin(ClawCalibrationTask(self))
        if self.task is not None and self.task.state == "running":
            self.task.step()
            self._trace.append(self._trace_row())
            if self.task.state != "running":
                self._write_trace()

    # ---- a record of every task, for working out what happened

    def _begin(self, task: Task) -> None:
        self.task = task
        self._trace = []
        self._trace_start = self.now

    def _trace_row(self) -> list:
        c, t = self.ctrl, self.task
        row = [f"{self.now - self._trace_start:.3f}", c.mode, t.status]
        for m in c.goal:
            row += [f"{c.goal[m]:.2f}", f"{c.target[m]:.2f}", f"{c.present[m]:.2f}", f"{c.load[m]:.1f}", c.state(m) or ""]
            row.append(f"{t.bias.get(m, 0.0):.2f}")
        return row

    def _write_trace(self) -> None:
        name = "pick" if isinstance(self.task, PickTask) else "claw_calibration"
        path = os.path.join(DEBUG_DIR, time.strftime("%Y%m%d-%H%M%S") + f"_{name}_{self.task.state}.csv")
        header = ["t", "mode", "status"]
        for m in self.ctrl.goal:
            header += [f"{m}.goal", f"{m}.target", f"{m}.pos", f"{m}.load_pct", f"{m}.state", f"{m}.bias"]
        rows = [header] + self._trace

        def write():
            os.makedirs(DEBUG_DIR, exist_ok=True)
            with open(path, "w", newline="") as f:
                csv.writer(f).writerows(rows)

        threading.Thread(target=write, daemon=True).start()

    # ---- display

    def messages(self) -> list[tuple[str, tuple[int, int, int]]]:
        out = []
        if self.teach == "confirm":
            out.append(("Calibrate the pick: the arm will go limp, so hold it. C again: start, other key: cancel", WARN))
        elif self.teach == "confirm_claw":
            out.append(("Redo only the claw camera step: the arm will go limp, so hold it. K again: start", WARN))
        elif self.teach == "claw_point":
            out.append(("Pawn near the middle (like e4). Squeeze the jaws shut on it, tips on the board. ENTER", INFO))
            out.append(("hold it until the motors come on, then let go: it rises by itself.   ESC: stop", TEXT))
        elif self.teach == "points":
            n = len(self.points)
            out.append(
                (
                    f"Point {n + 1}/{TEACH_POINTS}: pawn on {TEACH_SQUARES[n]} (or near). Squeeze the jaws shut on it, "
                    f"tips on the board. ENTER",
                    INFO,
                )
            )
            if n == TEACH_POINTS - 1:
                out.append(("this last one, near the middle, also teaches the claw camera (the arm then rises by itself)", WARN))
            out.append(("keep the wrist roll as it is.  BACKSPACE: undo a point   ESC: stop calibrating", TEXT))
        elif self.teach == "letgo":
            out.append((f"Keep holding it still: the motors take over in {max(0.0, self.letgo_at - self.now):.0f} s", WARN))
        if self.task is not None:
            color = {"running": INFO, "done": OK, "failed": ERROR}[self.task.state]
            out.append((f"{self.task.title}: {self.task.status}", color))
        if self.note:
            out.append(self.note)
        return out

    def status_lines(self) -> list[tuple[str, tuple[int, int, int]]]:
        lines = []
        cal = self.calibration
        if cal is None:
            lines.append(("pick: not calibrated (C)", WARN))
        else:
            claw = "claw ok" if cal.claw else "no claw cal."
            worst = max(cal.residual_mm)
            good = cal.claw and worst <= MAX_PICK_MISFIT
            lines.append((f"pick: {len(cal.points)} pts, worst {worst:.0f} mm, {claw}", OK if good else WARN))
        if self.task is not None and self.task.state == "failed":
            lines.append((f"last {self.task.title}: {self.task.status}"[:52], ERROR))
        view = self.vision.overhead
        if self.overhead_index is None:
            lines.append(("overhead camera: none", ERROR))
        elif view is None:
            lines.append(("overhead camera: waiting", TEXT))
        elif view.where is not None:
            lines.append((f"overhead: pawn on {pv.square_name(*view.where)}", OK))
        else:
            lines.append((f"overhead: {view.reason}", WARN))
        return lines

    def overlays(self) -> dict[int, list[tuple]]:
        out: dict[int, list[tuple]] = {}
        view = self.vision.overhead
        if self.overhead_index is not None and view is not None:
            shapes = []
            if view.board is not None:
                shapes.append(("dots", view.board.centres(), (0, 220, 120)))
            if view.pawn is not None:
                shapes.append(("circle", (view.pawn.u, view.pawn.v), view.pawn.radius + 6, (255, 220, 0)))
                shapes.append(("text", (view.pawn.u + view.pawn.radius + 8, view.pawn.v - 10), pv.square_name(*view.where), (255, 220, 0)))
            out[self.overhead_index] = shapes
        claw = self.vision.claw
        if self.claw_index is not None and claw is not None:
            shapes = []
            cal = self.calibration
            if cal and cal.claw:
                s = claw.size[0] / cal.claw["size"][0]
                shapes.append(("cross", (cal.claw["target"][0] * s, cal.claw["target"][1] * s), 18, (96, 170, 255)))
            if claw.pawn is not None:
                shapes.append(("circle", (claw.pawn.u, claw.pawn.v), claw.pawn.radius + 4, (255, 220, 0)))
            out[self.claw_index] = shapes
        return out

    # ---- debug pictures

    def save_debug(self, name: str, view) -> None:
        """Save the frame a decision was based on, with what was found, into pick_logs/."""
        image = view.frame.copy()
        if isinstance(view, OverheadView):
            image = pv.draw_board(image, view.board, view.pawn, view.where)
        else:
            for c in view.candidates:
                cv2.circle(image, (int(c.u), int(c.v)), int(c.radius) + 3, (0, 255, 255), 1)
            if view.pawn is not None:
                cv2.circle(image, (int(view.pawn.u), int(view.pawn.v)), int(view.pawn.radius) + 6, (0, 255, 0), 2)
            cal = self.calibration
            if cal and cal.claw:
                s = view.size[0] / cal.claw["size"][0]
                u, v = int(cal.claw["target"][0] * s), int(cal.claw["target"][1] * s)
                cv2.drawMarker(image, (u, v), (255, 128, 0), cv2.MARKER_CROSS, 30, 2)
        path = os.path.join(DEBUG_DIR, time.strftime("%Y%m%d-%H%M%S") + f"_{name}.jpg")
        raw = view.frame

        def write():
            os.makedirs(DEBUG_DIR, exist_ok=True)
            cv2.imwrite(path, image)
            cv2.imwrite(path.replace(".jpg", "_raw.jpg"), raw)  # unmarked, to re-run detection on

        threading.Thread(target=write, daemon=True).start()

    def close(self) -> None:
        self.vision.close()
