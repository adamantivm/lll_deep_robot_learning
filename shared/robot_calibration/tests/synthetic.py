"""Made-up calibration sessions with a known answer, for testing the solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from _board import Board, predict_detection
from _planner import sheet_pose
from _solver import View
from kinematics import CameraIntrinsics, JointMap, Kinematics, fk, invert, model, pose_matrix

# Jon's follower, as its servos hold it: the middle of each joint's range.
MIDDLE_TICKS = np.array([1979.0, 2073.5, 2013.5, 1920.0, 2048.5])
LOOK_DOWN_RANGES_DEG = np.array([[-45, 45], [-95, 35], [-60, 85], [30, 100], [-150, -30]], float)


@dataclass
class Session:
    board: Board
    views: list[View]
    truth: Kinematics  # the arm as it really is
    reference: Kinematics  # the arm as assumed before calibration
    T_base_board: np.ndarray
    zero_error_deg: np.ndarray  # what has to be added to the reference angles to get the truth
    page_offset: np.ndarray  # the FAR page as it really lies (see Board.page_offset)
    size: tuple[int, int] = (640, 480)


def make_session(
    n_views: int = 40,
    seed: int = 0,
    zero_error_deg=(0.0, 3.0, -4.0, 5.0, 0.0),
    signs=(1, 1, 1, 1, 1),
    pixel_noise: float = 0.3,
    joint_noise_deg: float = 0.3,
    camera_error=(0.02, -0.015, 0.03, 0.002, -0.0015, 0.001),
    sheet=(0.003, 0.004, 1.5),
    page_offset=(0.0012, -0.0008, 0.005),  # the FAR page, off where the marks put it
    min_corners: int = 8,
    revisit: int = 0,
) -> Session:
    rng = np.random.default_rng(seed)
    board = Board()
    intrinsics = CameraIntrinsics(
        (640, 480),
        np.array([[432.0, 0, 327.5], [0, 428.0, 233.0], [0, 0, 1]]),
        np.array([0.11, -0.19, 0.0012, -0.0008]),
    )
    signs = np.array(signs, float)
    zero_error = np.array(zero_error_deg, float)
    reference_map = JointMap(MIDDLE_TICKS, np.ones(5))
    # truth: angle_true = sign * (tick - zero_true) * k = sign-corrected reference angle + error
    truth_map = JointMap(MIDDLE_TICKS, signs).shifted(-zero_error * signs)
    truth = Kinematics(
        truth_map,
        model().T_gripper_camera @ pose_matrix(camera_error),
        intrinsics,
        calibrated=True,
    )
    reference = Kinematics(reference_map)
    T_base_board = sheet_pose(board, *sheet)
    laid = board.moved(page_offset)  # the target as it really lies; the tools are given `board`

    views, guard = [], 0
    while len(views) < n_views:
        guard += 1
        assert guard < 200000, "could not find enough poses that see the target"
        q = np.radians(rng.uniform(LOOK_DOWN_RANGES_DEG[:, 0], LOOK_DOWN_RANGES_DEG[:, 1]))
        ticks = np.round(truth_map.ticks(q))
        actual = truth_map.angles(ticks) + np.radians(rng.normal(0, joint_noise_deg, 5))
        T_base_camera = fk(actual) @ truth.T_gripper_camera
        if not 0.09 < T_base_camera[2, 3] < 0.33:
            continue
        seen = predict_detection(laid, intrinsics, invert(T_base_camera) @ T_base_board)
        if len(seen) < min_corners:
            continue
        seen.corners = seen.corners + rng.normal(0, pixel_noise, seen.corners.shape)
        seen.marker_corners = seen.marker_corners + rng.normal(
            0, 2 * pixel_noise, seen.marker_corners.shape
        )
        droop = np.round(rng.normal(0, 6, 5))  # the goal the servo did not quite reach
        views.append(
            View(ticks=ticks, detection=seen, goal=ticks + droop, name=f"view{len(views):03d}")
        )
    for i in range(revisit):  # the same goal reached again, seen with fresh noise
        first = views[i]
        actual = truth_map.angles(first.ticks) + np.radians(rng.normal(0, joint_noise_deg, 5))
        seen = predict_detection(
            laid, intrinsics, invert(fk(actual) @ truth.T_gripper_camera) @ T_base_board
        )
        seen.corners = seen.corners + rng.normal(0, pixel_noise, seen.corners.shape)
        seen.marker_corners = seen.marker_corners + rng.normal(
            0, 2 * pixel_noise, seen.marker_corners.shape
        )
        views.append(
            View(
                ticks=first.ticks.copy(),
                detection=seen,
                goal=first.goal.copy(),
                name=f"again{i:03d}",
            )
        )
    return Session(
        board, views, truth, reference, T_base_board, zero_error, np.array(page_offset, float)
    )
