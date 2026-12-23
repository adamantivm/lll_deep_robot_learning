import cv2
import mujoco
import numpy as np
import pytest
from conftest import REPO_ROOT
from kinematics import (
    ARM_JOINTS,
    CameraIntrinsics,
    JointMap,
    Kinematics,
    fk,
    gravity_torques,
    invert,
    model,
    mujoco_model,
    pose_matrix,
    pose_vector,
)
from lerobot.motors import MotorCalibration

MENAGERIE = REPO_ROOT / "odsc-lerobot-mujoco" / "assets" / "so101" / "so101.xml"


def mujoco_poses(m, q):
    """T_base_gripper, tool point, fixed-jaw tip and camera pose straight from MuJoCo."""
    data = mujoco.MjData(m)
    data.qpos[:5] = q
    mujoco.mj_forward(m, data)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = data.body("gripper").xmat.reshape(3, 3), data.body("gripper").xpos
    camera = np.eye(4)
    camera[:3, :3] = data.cam("wrist_cam").xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    camera[:3, 3] = data.cam("wrist_cam").xpos
    return T, data.site("gripperframe").xpos.copy(), camera, data


def random_angles(n, seed=0):
    return np.random.default_rng(seed).uniform(-1.6, 1.6, size=(n, 5))


def test_numpy_chain_equals_mujoco():
    m, kin = mujoco_model(), Kinematics(JointMap(np.zeros(5)))
    for q in random_angles(50):
        T, tcp, camera, data = mujoco_poses(m, q)
        assert np.allclose(fk(q), T, atol=1e-12)
        assert np.allclose((fk(q) @ model().T_gripper_tcp)[:3, 3], tcp, atol=1e-12)
        assert np.allclose(fk(q) @ kin.T_gripper_camera, camera, atol=1e-12)
        tip = fk(q)[:3, :3] @ model().tip_in_gripper + fk(q)[:3, 3]
        assert np.allclose(tip, data.site("fixed_jaw_tip").xpos, atol=1e-12)
    assert np.allclose(fk(random_angles(7)), [fk(q) for q in random_angles(7)])


@pytest.mark.skipif(not MENAGERIE.is_file(), reason="the full Menagerie model is not checked out")
def test_stripped_model_keeps_the_menagerie_frames():
    full = mujoco.MjModel.from_xml_path(str(MENAGERIE))
    for q in random_angles(20, seed=1):
        T, tcp, camera, _ = mujoco_poses(full, q)
        assert np.allclose(fk(q), T, atol=1e-9)
        assert np.allclose((fk(q) @ model().T_gripper_tcp)[:3, 3], tcp, atol=1e-9)
        assert np.allclose(fk(q) @ model().T_gripper_camera, camera, atol=1e-9)
    assert np.allclose(model().limits, [full.joint(j).range for j in ARM_JOINTS])


def test_zero_pose_is_the_l_shape():
    """At angle 0 the forearm and gripper point forward and the wrist camera sits beside the jaws."""
    tcp = (fk(np.zeros(5)) @ model().T_gripper_tcp)[:3, 3]
    assert tcp[0] > 0.35 and abs(tcp[1]) < 0.01 and 0.2 < tcp[2] < 0.3
    assert np.allclose(model().T_gripper_camera[:3, 3], [-0.003, 0.054, -0.053], atol=1e-3)


def test_joint_map_round_trip_and_signs():
    joint_map = JointMap(
        np.array([1979.0, 2073.5, 2013.5, 1920.0, 2048.5]), np.array([1, 1, -1, 1, 1.0])
    )
    ticks = np.array([1813, 912, 3109, 910, 1829.0])
    angles = joint_map.angles(ticks)
    assert np.allclose(joint_map.ticks(angles), ticks)
    assert np.isclose(np.degrees(angles[1]), (912 - 2073.5) * 360 / 4096)
    assert angles[2] < 0  # ticks above zero with sign -1
    moved = joint_map.shifted([0, 2.0, 0, 0, 0])
    assert np.isclose(np.degrees(moved.angles(ticks) - angles)[1], -2.0)


def test_lerobot_file_implies_zero_at_mid_range():
    calibration = {
        j: MotorCalibration(
            id=i + 1, drive_mode=0, homing_offset=10 * i, range_min=600 + i, range_max=3400
        )
        for i, j in enumerate((*ARM_JOINTS, "gripper"))
    }
    kin = Kinematics.from_lerobot(calibration)
    assert np.allclose(kin.joint_map.zero_ticks, [(600 + i + 3400) / 2 for i in range(5)])
    assert not kin.calibrated and kin.homing_offsets["wrist_roll"] == 40


def test_kinematics_file_round_trip(tmp_path):
    kin = Kinematics(
        joint_map=JointMap(
            np.array([1980.25, 2070.0, 2011.5, 1925.125, 2048.0]), np.array([1, 1, 1, -1, 1.0])
        ),
        T_gripper_camera=model().T_gripper_camera
        @ pose_matrix([0.01, -0.02, 0.03, 0.001, 0.002, -0.003]),
        intrinsics=CameraIntrinsics(
            (640, 480),
            np.array([[410.0, 0, 322], [0, 409, 238], [0, 0, 1]]),
            np.array([0.1, -0.2, 0.001, 0.002]),
        ),
        homing_offsets={"shoulder_pan": -1397},
        info={"poses": 48},
        calibrated=True,
    )
    path = tmp_path / "kinematics" / "arm.json"
    kin.save(path)
    again = Kinematics.load(path)
    assert np.allclose(again.joint_map.zero_ticks, kin.joint_map.zero_ticks)
    assert np.array_equal(again.joint_map.signs, kin.joint_map.signs)
    assert np.allclose(again.T_gripper_camera, kin.T_gripper_camera, atol=1e-9)
    assert np.allclose(again.intrinsics.K, kin.intrinsics.K) and again.intrinsics.size == (640, 480)
    assert (
        again.calibrated
        and again.info == {"poses": 48}
        and again.homing_offsets == kin.homing_offsets
    )
    ticks = np.array([1813, 912, 3109, 910, 1829.0])
    assert np.allclose(again.tcp(ticks), kin.tcp(ticks)) and np.allclose(
        again.tip(ticks), kin.tip(ticks)
    )


@pytest.mark.parametrize(
    "dist",
    [
        [0.12, -0.25, 0.001, -0.002],
        [0.1, -0.2, 0.001, 0.002, 0.05],
        [0.3, -0.1, 0.001, 0.002, 0.02, 0.2, -0.05, 0.01],
    ],
)
def test_projection_equals_opencv(dist):
    camera = CameraIntrinsics(
        (640, 480), np.array([[410.0, 0, 322], [0, 405, 236], [0, 0, 1]]), np.array(dist)
    )
    points = np.random.default_rng(2).uniform([-0.1, -0.08, 0.1], [0.1, 0.08, 0.3], size=(40, 3))
    expected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), camera.K, camera.dist)
    assert np.allclose(camera.project(points), expected.reshape(-1, 2), atol=1e-9)


def test_pose_helpers():
    T = pose_matrix([0.3, -0.2, 0.5, 0.1, 0.2, 0.3])
    assert np.allclose(invert(T) @ T, np.eye(4), atol=1e-12)
    assert np.allclose(pose_vector(T), [0.3, -0.2, 0.5, 0.1, 0.2, 0.3])
    assert pose_matrix(np.zeros((4, 6))).shape == (4, 4, 4)


def test_gravity_load_is_on_the_pitch_joints():
    """Stretched forward, gravity loads lift and elbow; pan and roll carry next to nothing."""
    torques = gravity_torques(np.radians([0, 60, -60, 0, 0]))
    assert abs(torques[0]) < 0.02 and abs(torques[4]) < 0.02
    assert abs(torques[1]) > 0.3 and abs(torques[1]) > abs(torques[2]) > abs(torques[3])
