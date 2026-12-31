from dataclasses import replace

import numpy as np
import pytest
from _board import predict_detection
from _solver import (
    FitOptions,
    View,
    board_in_camera,
    calibrate_intrinsics,
    fit_fixed_camera,
    merge_static,
    solve,
)
from kinematics import CameraIntrinsics, invert, pose_matrix, pose_vector
from synthetic import make_session


def pose_difference(a, b):
    """Rotation (deg) and distance (mm) between two poses."""
    v = pose_vector(invert(a) @ b)
    return np.degrees(np.linalg.norm(v[:3])), np.linalg.norm(v[3:]) * 1e3


@pytest.fixture(scope="module")
def session():
    return make_session(40, seed=1, revisit=4)


@pytest.fixture(scope="module")
def solution(session):
    return solve(
        session.board, session.views, session.size, session.reference, bootstrap=40, folds=5
    )


def test_recovers_the_zero_errors(session, solution):
    error = solution.zero_offsets_deg - session.zero_error_deg
    assert np.abs(error).max() < 0.45
    assert np.all(solution.zero_offsets_deg[[0, 4]] == 0), "pan and roll zeros are not fitted"
    # the fitted joint map turns ticks into the true angles
    ticks = session.views[0].ticks
    fitted = np.degrees(solution.kinematics.joint_map.angles(ticks))
    truth = np.degrees(session.truth.joint_map.angles(ticks))
    assert np.abs(fitted - truth).max() < 0.45
    assert solution.kinematics.calibrated and solution.reprojection_rms_px < 0.6


def test_recovers_camera_and_sheet(session, solution):
    rotation, distance = pose_difference(
        session.truth.T_gripper_camera, solution.kinematics.T_gripper_camera
    )
    assert rotation < 0.4 and distance < 1.5
    rotation, distance = pose_difference(session.T_base_board, solution.T_base_board)
    assert rotation < 0.4 and distance < 2.0
    K, true_K = solution.kinematics.intrinsics.K, session.truth.intrinsics.K
    assert np.abs(K - true_K).max() < 2.5
    assert solution.intrinsics_fitted and solution.intrinsics_views == len(session.views)


def test_finds_how_the_two_pages_lie(session, solution):
    """The FAR page was joined 1.4 mm and 0.29° off the marks: the pictures say so."""
    assert np.any(session.page_offset != 0) and not session.board.page_offset.any()
    error = solution.board.page_offset - session.page_offset
    assert np.linalg.norm(error[:2]) < 0.25e-3 and abs(np.degrees(error[2])) < 0.05
    assert np.all(solution.page_std[:2] < 0.3e-3) and np.degrees(solution.page_std[2]) < 0.06
    assert solution.page_views >= 5, "pictures that show both pages"
    # taking the pages as the marks put them leaves that error in the pixels
    blind = solve(
        session.board,
        session.views,
        session.size,
        session.reference,
        FitOptions(fit_pages=False),
        bootstrap=0,
        folds=0,
    )
    assert not blind.board.page_offset.any()
    assert blind.page_views == 0
    assert blind.reprojection_rms_px > 1.1 * solution.reprojection_rms_px


def test_bootstrap_spread_is_honest(session, solution):
    """The reported uncertainty has to be of the size of the actual error, not ten times smaller."""
    error = np.abs(solution.zero_offsets_deg - session.zero_error_deg)[1:4]
    std = solution.zero_std_deg[1:4]
    assert np.all((std > 0.05) & (std < 0.5))
    assert np.all(error < 4 * std + 0.05)
    low, high = solution.zero_interval_deg[1:4].T
    assert np.all(low < solution.zero_offsets_deg[1:4]) and np.all(
        solution.zero_offsets_deg[1:4] < high
    )


def test_metrics_tell_the_old_calibration_from_the_new(session, solution):
    m = solution.metrics
    before, held_out = m["reference_vs_camera"]["tcp_mm"], m["fitted_vs_camera_held_out"]["tcp_mm"]
    assert before["median"] > 4.0, "a 3-5 degree zero error must show as millimetres at the tool"
    assert held_out["median"] < 3.0 and held_out["n"] == len(session.views)
    assert m["reference_vs_fitted"]["tcp_mm"]["median"] > 4.0
    assert 0.1 < m["latent_rms_deg"]["elbow_flex"] < 0.5  # 0.3 deg of joint noise went in
    assert (
        m["droop"]["tcp_mm"]["n"] == len(session.views)
        and m["droop"]["joint_deg_max"]["elbow_flex"] > 0.3
    )
    assert m["repeatability"]["revisited_poses"] == 4 and m["repeatability"]["tcp_mm"]["max"] < 4.0


def test_per_view_deviations_beat_plain_reprojection():
    """With joint noise in the data, the fit that models it must find the zeros more accurately."""
    errors = {True: [], False: []}
    for seed in range(4):
        made = make_session(36, seed=10 + seed)
        for latent in (True, False):
            found = solve(
                made.board,
                made.views,
                made.size,
                made.reference,
                FitOptions(latent=latent),
                bootstrap=0,
                folds=0,
            )
            errors[latent].append(found.zero_offsets_deg - made.zero_error_deg)
    rms = {k: np.sqrt(np.mean(np.square(v))) for k, v in errors.items()}
    assert rms[True] < 0.3
    assert rms[True] < 0.8 * rms[False]


def test_converges_from_far_away_and_finds_flipped_signs():
    made = make_session(30, seed=3, zero_error_deg=(0, 12, -18, 15, 0), signs=(1, -1, 1, -1, 1))
    found = solve(
        made.board, made.views, made.size, made.reference, search_signs=True, bootstrap=0, folds=0
    )
    assert np.array_equal(found.signs, [1, -1, 1, -1, 1]) and found.sign_margin > 5
    assert np.abs(found.zero_offsets_deg - made.zero_error_deg).max() < 0.7
    ticks = made.views[0].ticks
    assert (
        np.abs(
            np.degrees(
                found.kinematics.joint_map.angles(ticks) - made.truth.joint_map.angles(ticks)
            )
        ).max()
        < 0.7
    )


def test_given_intrinsics_are_kept(session):
    found = solve(
        session.board,
        session.views,
        session.size,
        session.reference,
        intrinsics=session.truth.intrinsics,
        bootstrap=0,
        folds=0,
    )
    assert not found.intrinsics_fitted and found.kinematics.intrinsics is session.truth.intrinsics
    assert np.abs(found.zero_offsets_deg - session.zero_error_deg).max() < 0.45


def test_views_without_enough_points_are_left_out(session):
    views = list(session.views)
    poor = replace(
        views[0],
        detection=replace(
            views[0].detection,
            ids=views[0].detection.ids[:2],
            corners=views[0].detection.corners[:2],
            marker_ids=np.zeros(0, int),
            marker_corners=np.zeros((0, 4, 2)),
        ),
    )
    found = solve(
        session.board, [poor, *views[1:]], session.size, session.reference, bootstrap=0, folds=0
    )
    assert 0 not in found.used and len(found.used) == len(views) - 1
    with pytest.raises(ValueError, match="usable views"):
        solve(session.board, views[:4], session.size, session.reference, bootstrap=0, folds=0)


def test_single_image_pose_and_intrinsics(session):
    truth = session.truth
    intrinsics, rms, used = calibrate_intrinsics(session.board, session.views, session.size)
    # each page counts on its own here: a view with too little of either is left out
    assert len(session.views) - 4 <= used <= len(session.views) and rms < 0.6
    laid = session.board.moved(session.page_offset)
    assert calibrate_intrinsics(laid, session.views, session.size, pages_apart=False)[2] == 44
    assert abs(intrinsics.K[0, 0] - truth.intrinsics.K[0, 0]) < 2.5
    view = session.views[5]
    T_camera_board, error = board_in_camera(session.board, view.detection, truth.intrinsics)
    assert error < 1.5
    expected = invert(truth.camera_pose(view.ticks)) @ session.T_base_board
    rotation, distance = pose_difference(expected, T_camera_board)
    assert rotation < 1.5 and distance < 6.0  # one view, with 0.3 deg of joint noise in the truth


def test_pan_zero_can_be_taken_from_the_sheet():
    """The sheet is turned 1.5 degrees: trusting it turns the pan zero by as much, and nothing the
    fit predicts for the camera changes."""
    from _planner import describe_sheet
    from _solver import sheet_yaw
    from kinematics import fk

    made = make_session(30, seed=4)
    kept = solve(made.board, made.views, made.size, made.reference, bootstrap=8, folds=0)
    squared = solve(
        made.board, made.views, made.size, made.reference, bootstrap=8, folds=0, pan_from_board=True
    )
    yaw = np.degrees(sheet_yaw(kept.T_base_board))
    assert abs(yaw - 1.5) < 0.5, "the session's sheet lies 1.5 degrees turned"
    assert abs(describe_sheet(made.board, squared.T_base_board)["yaw_deg"]) < 1e-6
    assert np.isclose(squared.zero_offsets_deg[0], yaw) and kept.zero_offsets_deg[0] == 0
    assert np.allclose(squared.zero_offsets_deg[1:], kept.zero_offsets_deg[1:])
    assert 0.02 < squared.zero_std_deg[0] < 1.0, "and its uncertainty is reported"
    ticks = np.array([v.ticks for v in made.views])
    before = (
        invert(fk(kept.kinematics.joint_map.angles(ticks)) @ kept.kinematics.T_gripper_camera)
        @ kept.T_base_board
    )
    after = (
        invert(fk(squared.kinematics.joint_map.angles(ticks)) @ squared.kinematics.T_gripper_camera)
        @ squared.T_base_board
    )
    assert np.allclose(before, after, atol=1e-9)


def test_views_of_one_pose_leave_the_zeros_open_and_the_fit_says_so(session):
    """What a new arm's first look gives: one pose and a wiggle of each joint. The camera then says
    where it is, and nothing about which joint zero put it there."""
    truth, rng = session.truth, np.random.default_rng(0)
    base = session.views[0].ticks
    views = []
    for joint in range(5):
        for step in (-34.0, 0.0, 34.0):  # 3 degrees
            ticks = base + step * np.eye(5)[joint]
            seen = predict_detection(
                session.board,
                truth.intrinsics,
                invert(truth.camera_pose(ticks)) @ session.T_base_board,
            )
            seen.corners = seen.corners + rng.normal(0, 0.3, seen.corners.shape)
            views.append(View(ticks=ticks, detection=seen))
    found = solve(
        session.board,
        views,
        session.size,
        session.reference,
        intrinsics=truth.intrinsics,
        bootstrap=0,
        folds=0,
    )
    assert np.abs(found.zero_offsets_deg).max() < 12, "the prior keeps the fit from running off"
    assert found.zero_formal_std_deg[1:4].min() > 1.5, "and the fit reports that it does not know"
    assert np.all(found.zero_formal_std_deg[[0, 4]] == 0), "pan and roll are not fitted at all"


def test_many_views_outweigh_the_prior(session, solution):
    without = solve(
        session.board,
        session.views,
        session.size,
        session.reference,
        bootstrap=0,
        folds=0,
        prior=False,
    )
    assert np.abs(without.zero_offsets_deg - solution.zero_offsets_deg).max() < 0.05
    assert solution.zero_formal_std_deg[1:4].max() < 0.5


def test_a_handful_of_views_fits_one_focal_length_only(session):
    few, _, used = calibrate_intrinsics(session.board, session.views[:6], session.size)
    assert used == 6 and few.K[0, 0] == few.K[1, 1]
    assert few.K[0, 2] == (session.size[0] - 1) / 2 and np.all(few.dist[1:] == 0)
    assert abs(few.K[0, 0] - session.truth.intrinsics.K[0, 0]) < 25


def overhead_views(session, tilt_deg, focal=610.0, frames=30, seed=3):
    """What a camera standing 45 cm from the sheet's middle sees of it, picture after picture,
    while the arm hides a different part of the sheet each time. Returns the pictures' detections
    and the camera's true pose in the base frame."""
    rng = np.random.default_rng(seed)
    board = session.board.moved(session.page_offset)  # the pages as they really lie
    lens = CameraIntrinsics(
        (640, 480), np.array([[focal, 0, 319.5], [0, focal, 239.5], [0, 0, 1.0]]), np.zeros(4)
    )
    middle = board.corner_points.mean(axis=0)
    # Looking along the board's +z (into the table), turned about the board's x axis by the tilt.
    T_board_camera = pose_matrix([np.radians(tilt_deg), 0, 0, *middle]) @ pose_matrix(
        [0, 0, 0.02, 0, 0, -0.45]
    )
    full = predict_detection(board, lens, invert(T_board_camera))
    assert len(full) == len(board.corner_points)
    seen = []
    for _ in range(frames):
        hidden = rng.choice(full.marker_ids, size=4, replace=False)
        keep = ~np.isin(full.marker_ids, hidden)
        corners = np.array(
            [
                i
                for i in full.ids
                if not np.isin(board.marker_ids[board.corner_markers[i]], hidden).any()
            ],
            int,
        )
        seen.append(
            replace(
                full,
                ids=corners,
                corners=full.corners[corners] + rng.normal(0, 0.3, (len(corners), 2)),
                marker_ids=full.marker_ids[keep],
                marker_corners=full.marker_corners[keep] + rng.normal(0, 0.6, (keep.sum(), 4, 2)),
            )
        )
    return seen, session.T_base_board @ T_board_camera


def test_overhead_camera_is_placed_from_its_one_view_of_the_sheet(session):
    seen, truth = overhead_views(session, tilt_deg=27.0)
    merged, frames = merge_static(seen)
    assert frames == 30 and len(merged) == len(session.board.corner_points)
    # the fit is given the target as solve() hands it on: the pages as the wrist pictures show them
    laid = session.board.moved(session.page_offset)
    found = fit_fixed_camera(laid, seen, (640, 480), session.T_base_board)
    rotation, distance = pose_difference(truth, found.camera.T_base_camera)
    assert rotation < 0.3 and distance < 6.0
    focal = found.camera.intrinsics.K[0, 0]
    assert abs(focal - 610.0) < 3 * found.focal_std_px + 1 and found.focal_std_px < 8
    assert found.focal_decided and found.rms_px < 0.3 and abs(found.tilt_deg - 27.0) < 0.5
    # A spot on the table lands where the true camera shows it.
    spot = session.T_base_board[:3, 3] + [0.05, 0.03, 0.0]
    true_camera = replace(found.camera, T_base_camera=truth)
    true_camera.intrinsics.K[0, 0] = true_camera.intrinsics.K[1, 1] = 610.0
    true_pixel = true_camera.pixels(spot)
    true_camera.intrinsics.K[0, 0] = true_camera.intrinsics.K[1, 1] = focal
    assert np.linalg.norm(found.camera.pixels(spot) - true_pixel) < 1.5


def test_overhead_camera_looking_squarely_at_the_sheet_says_its_focal_length_is_open(session):
    seen, _ = overhead_views(session, tilt_deg=0.0)
    found = fit_fixed_camera(session.board, seen, (640, 480), session.T_base_board)
    assert not found.focal_decided
    with pytest.raises(ValueError, match="only"):
        fit_fixed_camera(session.board, seen[:0], (640, 480), session.T_base_board)
