"""compare.py on made-up arms whose differences are known."""

import compare
import numpy as np
import pytest
from _lerobot_io import save_calibration
from _session import kinematics_file
from common import load_config
from kinematics import CameraIntrinsics, FixedCamera, Kinematics, model, pose_matrix
from test_arm_monitor import calibration
from test_cli import SETUP

# What each arm's zeros are off by (lift, elbow, wrist flex; degrees) and how its camera sits.
ARMS = {
    "exact": ((0.0, 0.0, 0.0), np.zeros(6), 407.0),
    "twin": ((0.0, 0.0, 0.0), np.zeros(6), 407.0),
    "bent": ((-3.0, -7.0, -1.0), [0.1, 0.0, 0.0, 0.0, 0.01, -0.03], 480.0),
}


@pytest.fixture(scope="module")
def robots(tmp_path_factory):
    out = []
    for name, (zeros, camera, focal) in ARMS.items():
        root = tmp_path_factory.mktemp(name)
        (root / "setup.toml").write_text(SETUP.format(root=root).replace("test_desk", name))
        cfg = load_config(root / "setup.toml")
        save_calibration(cfg.calibration_file, calibration())
        kin = Kinematics.from_lerobot(calibration())
        kin.joint_map = kin.joint_map.shifted(-np.array([0.0, *zeros, 0.0]))
        kin.T_gripper_camera = model().T_gripper_camera @ pose_matrix(camera)
        K = np.array([[focal, 0, 319.5], [0, focal, 239.5], [0, 0, 1.0]])
        kin.intrinsics, kin.calibrated = CameraIntrinsics((640, 480), K, np.zeros(4)), True
        if name != "twin":  # 45 cm above a spot 25 cm in front of the base, looking straight down
            lens = CameraIntrinsics((640, 480), K.copy(), np.zeros(4))
            T = pose_matrix([np.pi, 0, 0, 0.25, 0.0, 0.45])
            if name == "bent":
                T = T @ pose_matrix([0, 0, 0, 0.03, 0.0, 0.0])
            kin.top_camera = FixedCamera(T, lens)
        kin.save(kinematics_file(cfg))
        out.append(compare.load_robot(root / "setup.toml"))
    return out


def test_an_arm_with_mid_range_zeros_matches_the_simple_model(robots):
    result = compare.compare(robots, count=200)
    exact, bent = result["robots"]["exact"], result["robots"]["bent"]
    assert exact["gripper_mm"]["max"] < 0.3 and exact["gripper_deg"]["max"] < 0.1
    assert exact["mount_mm"] < 1e-6 and exact["object_in_base_mm"]["max"] < 0.5
    assert np.allclose(bent["zero_offsets_deg"], [0, -3, -7, -1, 0], atol=0.02)
    assert bent["gripper_mm"]["median"] > 20 and abs(bent["gripper_deg"]["median"] - 11) < 0.1
    assert abs(bent["mount_mm"] - np.hypot(10, 30)) < 0.01 and abs(bent["mount_deg"] - 5.73) < 0.01
    assert abs(bent["focal_px"] - 480) < 1e-6


def test_arms_are_compared_pair_by_pair(robots):
    result = compare.compare(robots, count=200)
    pairs = result["pairs"]
    assert set(pairs) == {("exact", "twin"), ("exact", "bent"), ("twin", "bent")}
    same, other = pairs[("exact", "twin")], pairs[("exact", "bent")]
    assert same["gripper_mm"]["max"] < 1e-6 and same["pixels"]["max"] < 1e-6
    assert same["object_in_base_mm"]["max"] < 1e-6 and same["camera_mm"] < 1e-9
    # Against an exact arm, the other arm's distance is its own error against the simple model.
    assert (
        abs(other["gripper_mm"]["median"] - result["robots"]["bent"]["gripper_mm"]["median"]) < 0.3
    )
    assert other["pixels"]["median"] > 20 and other["object_in_gripper_mm"]["median"] > 20


def test_overhead_cameras_are_described_and_compared_where_calibrated(robots):
    result = compare.compare(robots, count=100)
    exact, twin = result["robots"]["exact"], result["robots"]["twin"]
    assert "top_camera" not in twin
    top = exact["top_camera"]
    assert np.allclose(top["position_mm"], [250, 0, 450]) and top["down_deg"] < 1e-6
    assert np.allclose(top["looks_at_mm"], [250, 0, 0], atol=1e-6)
    pair = result["pairs"][("exact", "bent")]
    assert abs(pair["top_camera_mm"] - 30) < 1e-6 and pair["top_camera_deg"] < 1e-6
    # 3 cm sideways, seen from 45 cm by lenses of 407 and 480 px: tens of pixels
    assert 20 < pair["top_pixels"]["median"] < 80
    assert "top_camera_mm" not in result["pairs"][("exact", "twin")]
    text = compare.report(result)
    assert "5. Overhead cameras" in text and "cameras sit 30 mm" in text
    assert "no setup has its overhead camera" in compare.report(compare.compare(robots[1:2], 50))


def test_poses_are_ones_every_arm_can_reach(robots):
    degrees = compare.working_poses(robots, 300)
    for robot in robots:
        limits = robot.limits_deg()
        assert np.all(degrees > limits[:, 0]) and np.all(degrees < limits[:, 1])


def test_report_and_picture(robots, tmp_path):
    result = compare.compare(robots, count=100)
    text = compare.report(result)
    assert "exact / bent" in text and "needs two" not in text
    compare.figure(robots, result).savefig(tmp_path / "comparison.png", dpi=60)
    assert (tmp_path / "comparison.png").stat().st_size > 20000
    alone = compare.compare(robots[:1], count=100)
    assert "needs two calibrated arms" in compare.report(alone)
    compare.figure(robots[:1], alone).savefig(tmp_path / "alone.png", dpi=60)


def test_marks_answer_the_mouse_with_their_numbers(robots):
    result = compare.compare(robots, count=100)
    fig = compare.figure(robots, result)
    fig.canvas.draw()
    zeros, _pose, spread, matrix = fig.axes[:3] + fig.axes[4:5]
    name = robots[0].name
    x = result["robots"][name]["zero_offsets_deg"][1]
    y = 0 - (len(robots) - 1) / 2 * 0.16  # the first arm's row for the first fitted joint
    said = fig.text_at(*zeros.transData.transform((x, y)))
    assert name in said and "shoulder_lift" in said and f"{x:+.2f}" in said
    median = result["robots"][name]["gripper_mm"]["median"]
    assert "median" in fig.text_at(*spread.transData.transform((median, 0)))
    between = fig.text_at(*matrix.transData.transform((1.3, 0.2)))  # anywhere in the cell
    assert robots[0].name in between and robots[1].name in between and "worst" in between
    assert fig.text_at(*matrix.transData.transform((0, 0))) is None, "an arm against itself"
    assert fig.text_at(5, 5) is None, "the corner of the figure"
