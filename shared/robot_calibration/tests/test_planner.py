import numpy as np
import pytest
from _board import Board, BoardSpec
from _planner import (
    BASE_FRONT_X,
    Planner,
    Scene,
    Settings,
    describe_sheet,
    error_cases,
    first_pass,
    path_ok,
    render_plan,
    sheet_pose,
    skeleton,
)
from kinematics import Kinematics, fk, model
from test_arm_monitor import REST, calibration

MARGINS = np.array([0.035, 0.012, 0.012])


@pytest.fixture(scope="module")
def planner():
    board = Board()
    return Planner(
        Kinematics.from_lerobot(calibration()), calibration(), board, sheet_pose(board), seed=0
    )


def test_sheet_pose_and_its_description_agree():
    board = Board()
    T = sheet_pose(board, gap=0.062, lateral=-0.011, yaw_deg=3.5, table_z=0.002)
    found = describe_sheet(board, T)
    assert np.allclose(
        [
            found["gap_mm"],
            found["lateral_mm"],
            found["yaw_deg"],
            found["height_mm"],
            found["tilt_deg"],
        ],
        [62, -11, 3.5, 2, 0],
        atol=1e-6,
    )
    # square to the robot: the sheet's x runs to the robot's right, its y towards the robot, z down
    T = sheet_pose(board)
    assert np.allclose(T[:3, :3], [[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    # the middle of the NEAR page's edge towards the robot touches the runners under the base
    robot_side_edge = T @ [0.1225, 0.315, 0, 1]
    assert np.allclose(robot_side_edge[:3], [0.06434, 0, 0], atol=1e-9)
    assert BASE_FRONT_X - 0.06434 < 0.0005, "the plate's front is just above the runners' ends"
    # the one-page target of version 1 lay 50 mm in front of the base plate
    old = Board(BoardSpec.from_json({"squares_x": 5, "squares_y": 7, "version": 1}))
    robot_side_edge = sheet_pose(old) @ [0.0875, 0.245 + 0.0224, 0, 1]
    assert np.allclose(robot_side_edge[:3], [BASE_FRONT_X + 0.05, 0, 0], atol=1e-9)


def test_clearance_knows_the_table_the_fold_and_free_space():
    scene = Scene()
    up = np.radians([0, -30, 0, 60, -90])
    table, fold, other = scene.clearance(up)
    assert table > 0.1 and fold > 0.03 and other > 0.02
    reaching_down = np.radians([0, 60, 40, 60, -90])
    assert scene.clearance(reaching_down)[0] < 0, "the gripper is modelled inside the table here"
    rest = Kinematics.from_lerobot(calibration()).angles(REST[:5])
    assert scene.clearance(rest)[1] < 0.005, "folded at rest the arm lies on its own end stops"
    lifted = Scene(table_z=0.05)
    assert np.isclose(lifted.clearance(up)[0], table - 0.05, atol=1e-6)
    tip = fk(up)[:3, :3] @ model().tip_in_gripper + fk(up)[:3, 3]
    assert np.all(scene.extent(up) >= [tip[0], abs(tip[1]), tip[2]])


def test_error_cases_cover_every_corner():
    cases = np.degrees(error_cases(12.0))
    assert cases.shape == (17, 5) and np.allclose(cases[0], 0)
    assert {tuple(c) for c in np.sign(cases[1:, 1:]).astype(int)} == {
        (a, b, c, d) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1) for d in (-1, 1)
    }
    assert np.allclose(np.abs(cases[1:]), 12.0) and set(np.sign(cases[1:, 0])) == {-1.0, 1.0}
    assert error_cases(0).shape == (1, 5)


def test_path_rule():
    free = np.tile([0.1, 0.05, 0.05], (6, 1))
    assert path_ok(free, MARGINS)
    dip = free.copy()
    dip[3, 0] = 0.01
    assert not path_ok(dip, MARGINS), "room lost in the middle of a path"
    leaving_the_fold = free.copy()
    leaving_the_fold[:3, 1] = [-0.02, -0.005, 0.008]
    assert path_ok(leaving_the_fold, MARGINS), "starting on the end stops and coming steadily away"
    assert path_ok(leaving_the_fold[::-1], MARGINS), "and folding down onto them again"
    back_and_forth = leaving_the_fold.copy()
    back_and_forth[:3, 1] = [-0.005, -0.02, 0.008]
    assert not path_ok(back_and_forth, MARGINS), "getting worse before it gets better"
    never_free = np.tile([0.1, -0.01, 0.05], (4, 1)) + np.outer(np.arange(4), [0, 0.002, 0])
    assert path_ok(never_free, MARGINS) and path_ok(never_free[::-1], MARGINS)
    assert not path_ok(never_free[[0, 2, 1, 3]], MARGINS)


def test_sampled_poses_keep_their_promises(planner):
    settings = first_pass(12.0)
    pool = planner.sample(settings, 30)
    assert len(pool) == 30
    for pose in pool[:8]:
        for error in error_cases(settings.error_deg):
            assert np.all(planner.scene.clearance(pose.q + error) >= settings.margins - 1e-9)
        assert len(planner.seen(pose.q)) >= settings.min_corners
        assert settings.camera_height[0] <= pose.camera_height <= settings.camera_height[1]
        assert np.all(pose.q > planner.q_low) and np.all(pose.q < planner.q_high)
    low = planner.sample(Settings(error_deg=2.0), 30)
    assert min(p.camera_height for p in low) < 0.16, (
        "with the zeros known, the camera may come close"
    )
    assert min(p.clearance[0] for p in low) >= 0.035


def test_tour_reaches_the_poses_by_safe_paths_and_unfolds_from_rest(planner):
    settings = first_pass(12.0)
    pool = planner.sample(settings, 60)
    hub = planner.first_look(settings, pool)
    assert abs(np.degrees(hub.q[0])) < 12 and hub.clearance[0] >= 0.08
    rest = planner.kinematics.angles(REST[:5])
    assert planner.path_is_safe(rest, hub.q, settings) and planner.path_is_safe(
        hub.q, rest, settings
    )
    chosen = planner.spread(pool, 8, first=hub)
    assert len({id(p) for p in chosen}) == 8
    legs, dropped = planner.tour(hub.q, chosen, settings, hub=hub.q)
    assert len(legs) + len(dropped) == 8 and len(legs) >= 6
    here = hub.q
    for leg in legs:
        for q in (*leg.via, leg.pose.q):
            assert planner.path_is_safe(here, q, settings)
            here = q
    assert [leg.pose.name for leg in legs] == [f"{i:03d}" for i in range(len(legs))]
    spread_deg = np.degrees(np.ptp([leg.pose.q for leg in legs], axis=0))
    assert spread_deg[0] > 30 and spread_deg[3] > 15, "the chosen poses differ from each other"


def test_a_pose_into_the_table_is_never_offered(planner):
    assert planner.check(np.radians([0, 60, 40, 60, -90]), Settings(error_deg=0.0)) is None
    assert planner.check(planner.q_high + 0.1, Settings()) is None


def test_plan_pictures_are_written(planner, tmp_path):
    settings = first_pass(12.0)
    legs, _ = planner.tour(np.radians([0, -30, 0, 60, -90]), planner.sample(settings, 6), settings)
    files = render_plan(planner, planner.kinematics.angles(REST[:5]), legs, tmp_path, "test")
    assert [f.name for f in files] == ["plan_overview.png", "plan_views.png"] and all(
        f.stat().st_size > 5000 for f in files
    )
    points, camera = skeleton(np.zeros(5), planner.kinematics.T_gripper_camera)
    assert points.shape == (7, 3) and points[-1, 0] > 0.35 and camera[0] > 0.3
