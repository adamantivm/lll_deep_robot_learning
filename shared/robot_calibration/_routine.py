"""What collect.py and park.py do with the arm: capture a view, go somewhere, come home."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from _arm import rest_ticks
from _board import Board, Detection
from _cameras import FrameStream, largest_shift, merge_detections
from _lerobot_io import ARM_JOINTS, DEG_PER_TICK, MOTORS
from _monitor import Monitor, Stop
from _planner import Planner, Settings
from _solver import board_in_camera
from kinematics import Kinematics, invert, model

GRIPPER_OPENING = 0.6  # of its range, while calibrating: enough to keep the jaws out of the view


@dataclass
class Estimate:
    """What is believed about the arm and the sheet at this moment, and how wrong it may be."""

    kinematics: Kinematics
    T_base_board: np.ndarray
    error_deg: float

    def planner(self, calibration: dict, board: Board, seed: int = 0) -> Planner:
        return Planner(self.kinematics, calibration, board, self.T_base_board, seed=seed)

    def to_json(self) -> dict:
        return {
            "kinematics": self.kinematics.to_json(),
            "T_base_board": np.round(self.T_base_board, 9).tolist(),
            "error_deg": float(self.error_deg),
        }

    @classmethod
    def from_json(cls, data: dict) -> Estimate:
        return cls(
            Kinematics.from_json(data["kinematics"]),
            np.array(data["T_base_board"], float),
            float(data["error_deg"]),
        )


def gripper_ticks(calibration: dict, opening: float = GRIPPER_OPENING) -> float:
    c = calibration["gripper"]
    return float(round(c.range_min + opening * (c.range_max - c.range_min)))


def to_ticks(estimate: Estimate, q, gripper: float) -> np.ndarray:
    """Model angles (5,) -> goal ticks for all six motors."""
    return np.rint(np.r_[estimate.kinematics.joint_map.ticks(q), gripper])


@dataclass
class Capture:
    ticks: np.ndarray  # (6,) median position while the frames were taken
    detection: Detection
    image: np.ndarray
    frames: int
    spread_px: float
    rest_ms: float  # how long the joints had been still when the first of those frames arrived
    ticks_spread: float  # the most any joint's reading changed from then to the last frame


def capture(
    monitor: Monitor,
    stream: FrameStream,
    frames: int = 5,
    timeout: float = 6.0,
    still_px: float = 0.5,
    still_ticks: float = 3.0,
    quiet: float = 0.15,
) -> Capture:
    """One view, taken only while the arm stands still.

    The camera and the servo bus both arrive over USB, late by amounts that vary, so nothing here
    pairs a frame with a joint reading by its time of arrival. Instead: the joint readings must
    not change by more than `still_ticks` (a quarter of a degree; the encoders flicker by a tick),
    frames only count once that has lasted `quiet` seconds (longer than a frame takes to arrive),
    `frames` of them in a row must show the target in the same place, and any joint movement in
    between starts all of it over. The result is the per-point median of those frames with the
    median joint reading over the same stretch. A target that is not in view gives an empty
    detection, and so does an arm that never comes to rest."""
    monitor.settle()
    start = monitor.now()
    last_number, delivered = stream.wait_for_frame().number, 0
    kept, readings, low, high, first_at = [], [], None, None, None
    while monitor.now() - start < timeout:
        ticks = monitor.tick().ticks
        now = monitor.now()
        if readings and max((high - ticks).max(), (ticks - low).max()) > still_ticks:
            kept, readings, first_at = [], [], None  # a joint moved: not at rest after all
        if not readings:
            low, high = ticks.copy(), ticks.copy()
        low, high = np.minimum(low, ticks), np.maximum(high, ticks)
        readings.append((now, ticks))
        frame = stream.latest()
        if frame.number == last_number:
            continue
        last_number, delivered = frame.number, delivered + 1
        if now - readings[0][0] < quiet:
            continue  # may still show the arm moving
        if kept and largest_shift(kept[-1].detection, frame.detection) > still_px:
            kept, first_at = [], None
        if not kept:
            first_at = now
        kept.append(frame)
        if len(kept) >= frames:
            break
    if not delivered:
        raise Stop("error", f"camera {stream.camera.name} stopped delivering frames")
    if not kept:
        nothing = Detection(
            np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, int), np.zeros((0, 4, 2))
        )
        return Capture(readings[-1][1], nothing, stream.latest().image, 0, 0.0, 0.0, float("nan"))
    detection, spread = merge_detections([f.detection for f in kept])
    # The joint readings that go with the frames: from a frame's delay before the first one on.
    during = np.array([ticks for at, ticks in readings if at >= first_at - quiet])
    return Capture(
        np.median(during, axis=0),
        detection,
        kept[-1].image,
        len(kept),
        spread,
        (first_at - readings[0][0]) * 1e3,
        float(np.ptp(during, axis=0).max()),
    )


def heights_from_view(
    board: Board, detection: Detection, estimate: Estimate
) -> tuple[float, float] | None:
    """How high the camera and the tip of the fixed jaw are above the sheet, from the image alone.
    Does not depend on the joint zeros: it is what the camera itself says."""
    intrinsics = estimate.kinematics.intrinsics
    if intrinsics is None:
        from kinematics import CameraIntrinsics

        intrinsics = CameraIntrinsics.nominal()
    found = board_in_camera(board, detection, intrinsics)
    if found is None:
        return None
    T_board_camera = invert(found[0])
    tip_in_camera = (
        invert(estimate.kinematics.T_gripper_camera) @ np.r_[model().tip_in_gripper, 1.0]
    )
    tip_in_board = T_board_camera @ tip_in_camera
    return float(-T_board_camera[2, 3]), float(-tip_in_board[2])  # the sheet's z axis points down


def _on_leg(ticks, start, end, within_deg: float = 3.0) -> bool:
    """Whether a pose lies on the straight joint-space line from start to end (all in ticks)."""
    line = end - start
    along = np.clip((ticks - start) @ line / max(float(line @ line), 1e-9), 0.0, 1.0)
    return bool(np.abs(ticks - (start + along * line)).max() * DEG_PER_TICK <= within_deg)


def go_home(
    monitor: Monitor,
    estimate: Estimate,
    calibration: dict,
    board: Board,
    hub_ticks,
    rest,
    speed: float,
    slow: float,
    say=print,
    trail=None,
) -> None:
    """From wherever the arm is: up to the first look-down pose, then fold down to rest.
    Every stretch is checked against the model first; a stretch that cannot be shown safe is not
    driven, and the arm is frozen instead.

    trail: the goals (ticks) the arm has been sent to since it stood at the first look-down pose,
    oldest first, the last one being where it is or was heading. When the straight line up from
    here cannot be shown safe, the arm goes back along them, the way it came, until one can."""
    planner = estimate.planner(calibration, board)
    settings = Settings(error_deg=estimate.error_deg, table_margin=0.03)
    angles = estimate.kinematics.joint_map.angles
    here, hub, home = (
        angles(monitor.arm.goal[:5]),
        angles(np.asarray(hub_ticks, float)[:5]),
        angles(np.asarray(rest, float)[:5]),
    )
    gripper = monitor.arm.goal[5]
    if np.degrees(np.abs(here - hub).max()) > 1.0:
        back = [np.asarray(goal, float) for goal in (trail or [])]
        # A trail is only the way back while the arm is still on its last stretch.
        if len(back) < 2 or not _on_leg(monitor.arm.goal[:5], back[-2][:5], back[-1][:5]):
            back = []
        back = back[:-1]
        while not planner.path_is_safe(here, hub, settings):
            if not back:
                monitor.arm.hold("no safe way up")
                raise Stop(
                    "error", "cannot show a safe way from here up to the first look-down pose"
                )
            say("no straight line up from here can be shown safe: going back the way the arm came")
            monitor.move(np.r_[back[-1][:5], gripper], speed)
            here = angles(back.pop()[:5])
        say("going up to the first look-down pose")
        monitor.move(np.r_[np.asarray(hub_ticks, float)[:5], gripper], speed)
    if not planner.path_is_safe(hub, home, settings):
        monitor.arm.hold("no safe way down")
        raise Stop("error", "cannot show a safe way from the first look-down pose down to rest")
    say("folding down to rest")
    monitor.move(np.r_[np.asarray(rest, float)[:5], gripper], slow)
    monitor.move(np.asarray(rest, float), slow)  # the gripper last
    monitor.settle()


def default_rest(calibration: dict) -> np.ndarray:
    """The team's rest pose (shared/lego_box/common.py), as ticks this arm can reach."""
    from common import REST_POSE
    from kinematics import lerobot_degrees_to_ticks

    ticks = np.r_[lerobot_degrees_to_ticks(calibration, REST_POSE), 0.0]
    return rest_ticks(calibration, ticks)


__all__ = [
    "ARM_JOINTS",
    "MOTORS",
    "Capture",
    "Estimate",
    "capture",
    "go_home",
    "gripper_ticks",
    "heights_from_view",
    "to_ticks",
]
