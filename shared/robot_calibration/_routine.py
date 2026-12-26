"""What collect.py and park.py do with the arm: capture a view, go somewhere, come home."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from _arm import rest_ticks
from _board import Board, Detection
from _cameras import FrameStream, largest_shift, merge_detections
from _lerobot_io import ARM_JOINTS, MOTORS
from _monitor import Monitor, Stop
from _planner import Leg, Planner, Settings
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


def follow(monitor: Monitor, estimate: Estimate, leg: Leg, gripper: float, speed: float) -> None:
    """Drive along a planned leg: through its way-points, then to its pose."""
    for q in (*leg.via, leg.pose.q):
        monitor.move(to_ticks(estimate, q, gripper), speed)


@dataclass
class Capture:
    ticks: np.ndarray  # (6,) median position while the frames were taken
    detection: Detection
    image: np.ndarray
    frames: int
    spread_px: float


def capture(
    monitor: Monitor,
    stream: FrameStream,
    frames: int = 5,
    timeout: float = 4.0,
    still_px: float = 0.5,
) -> Capture:
    """Wait until the arm is still, then for `frames` camera frames in a row in which the target
    does not move, and return their per-point median. If the target is not in view the result is an
    empty detection; if the picture never comes to rest, whatever the last frames showed."""
    monitor.settle()
    period = monitor.settings.period
    first = stream.wait_for_frame()
    last_number, kept, positions = first.number, [], []
    for _ in range(int(timeout / period)):
        positions.append(monitor.tick().ticks)
        frame = stream.latest()
        if frame.number == last_number:
            continue
        last_number = frame.number
        if kept and largest_shift(kept[-1].detection, frame.detection) > still_px:
            kept, positions = [], positions[-1:]
        kept.append(frame)
        if len(kept) >= frames:
            break
    if not kept:
        raise Stop("error", f"camera {stream.camera.name} stopped delivering frames")
    detection, spread = merge_detections([f.detection for f in kept])
    return Capture(
        np.median(np.array(positions), axis=0), detection, kept[-1].image, len(kept), spread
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
) -> None:
    """From wherever the arm is: up to the first look-down pose, then fold down to rest.
    Every stretch is checked against the model first; a stretch that cannot be shown safe is not
    driven, and the arm is frozen instead."""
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
        if not planner.path_is_safe(here, hub, settings):
            monitor.arm.hold("no safe way up")
            raise Stop("error", "cannot show a safe way from here up to the first look-down pose")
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
    "follow",
    "go_home",
    "gripper_ticks",
    "heights_from_view",
    "to_ticks",
]
