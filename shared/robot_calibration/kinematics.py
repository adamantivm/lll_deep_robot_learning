"""SO-101 follower kinematics that can be calibrated: servo ticks -> where the gripper and the wrist
camera really are. Used by the calibration tools; usable by anything that needs forward kinematics.

    from kinematics import Kinematics           # with shared/robot_calibration on sys.path
    kin = Kinematics.for_setup(load_config("jon_cart"))
    T_base_gripper = kin.gripper_pose(ticks)    # ticks: raw Present_Position of the five arm joints

Conventions
- Joint angles are those of so101_calib.xml (the MuJoCo Menagerie SO101 joint frames), in radians,
  in ARM_JOINTS order. A tick becomes an angle through a JointMap:
      angle = sign * (tick - zero_tick) * 2 pi / 4096
  Ticks are raw Present_Position values, so they include the homing offset stored in the servo.
- T_a_b is the pose of frame b in frame a: it turns coordinates in b into coordinates in a.
- Base frame: x forward, y left, z up. Camera frames follow OpenCV: x right, y down, z forward.
- Lengths in metres.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from _lerobot_io import ARM_JOINTS, LEROBOT_DEG_PER_TICK, MOTORS, TICKS_PER_TURN, middle_ticks
from scipy.spatial.transform import Rotation

__all__ = [
    "ARM_JOINTS",
    "MOTORS",
    "CameraIntrinsics",
    "FixedCamera",
    "JointMap",
    "Kinematics",
    "fk",
    "model",
]

MODEL_XML = Path(__file__).resolve().parent / "so101_calib.xml"
RAD_PER_TICK = 2 * np.pi / TICKS_PER_TURN
FORMAT = "so101-kinematics-v1"


# ---- poses


def pose_matrix(vector) -> np.ndarray:
    """(..., 6) rotation vector + translation -> (..., 4, 4)."""
    vector = np.asarray(vector, float)
    T = np.zeros(vector.shape[:-1] + (4, 4))
    T[..., :3, :3] = (
        Rotation.from_rotvec(vector[..., :3].reshape(-1, 3))
        .as_matrix()
        .reshape(vector.shape[:-1] + (3, 3))
    )
    T[..., :3, 3] = vector[..., 3:]
    T[..., 3, 3] = 1.0
    return T


def pose_vector(T) -> np.ndarray:
    """(4, 4) -> rotation vector + translation."""
    T = np.asarray(T, float)
    return np.concatenate([Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]])


def invert(T) -> np.ndarray:
    """Inverse of rigid transforms, (..., 4, 4)."""
    T = np.asarray(T, float)
    out = np.zeros_like(T)
    R = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3] = R
    out[..., :3, 3] = -(R @ T[..., :3, 3:4])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def rotation_angle_deg(R) -> np.ndarray:
    """Angle of rotation matrices (..., 3, 3), degrees."""
    cos = (np.trace(np.asarray(R), axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


# ---- the robot model


@dataclass(frozen=True)
class Model:
    fixed: np.ndarray  # (5, 4, 4): frame of joint i at angle 0, in the frame of joint i-1 (or base)
    limits: np.ndarray  # (5, 2) joint ranges of the model, radians
    T_gripper_tcp: np.ndarray  # tool centre point between the jaws ("gripperframe")
    tip_in_gripper: np.ndarray  # (3,) tip of the fixed jaw
    T_gripper_camera: np.ndarray  # wrist camera as the CAD model has it (OpenCV axes)
    camera_fovy_deg: float


@lru_cache(maxsize=1)
def mujoco_model():
    import mujoco

    return mujoco.MjModel.from_xml_path(str(MODEL_XML))


@lru_cache(maxsize=1)
def model() -> Model:
    import mujoco

    m = mujoco_model()

    def frame(pos, quat) -> np.ndarray:
        T = np.eye(4)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(quat, float))
        T[:3, :3], T[:3, 3] = R.reshape(3, 3), pos
        return T

    fixed, limits, parent = [], [], m.body("base").id
    for name in ARM_JOINTS:
        joint = m.joint(name)
        body = int(joint.bodyid[0])
        # The numpy chain below relies on this layout: each joint turns its own body about the
        # body's z axis through the body's origin, and the bodies form one chain.
        assert m.body_parentid[body] == parent, f"{name} is not chained to the previous joint"
        assert np.allclose(joint.pos, 0) and np.allclose(joint.axis, [0, 0, 1]), name
        fixed.append(frame(m.body_pos[body], m.body_quat[body]))
        limits.append(joint.range.copy())
        parent = body
    gripper = parent

    def in_gripper(body: int, T: np.ndarray) -> np.ndarray:
        while body != gripper:
            T = frame(m.body_pos[body], m.body_quat[body]) @ T
            body = int(m.body_parentid[body])
        return T

    tcp, tip, camera = m.site("gripperframe"), m.site("fixed_jaw_tip"), m.camera("wrist_cam")
    T_camera = in_gripper(int(camera.bodyid[0]), frame(camera.pos, camera.quat))
    T_camera[:3, :3] = T_camera[:3, :3] @ np.diag([1.0, -1.0, -1.0])  # MuJoCo looks along -z, y up
    return Model(
        fixed=np.array(fixed),
        limits=np.array(limits),
        T_gripper_tcp=in_gripper(int(tcp.bodyid[0]), frame(tcp.pos, tcp.quat)),
        tip_in_gripper=in_gripper(int(tip.bodyid[0]), frame(tip.pos, tip.quat))[:3, 3],
        T_gripper_camera=T_camera,
        camera_fovy_deg=float(camera.fovy[0]),
    )


def fk(q) -> np.ndarray:
    """T_base_gripper for joint angles q (..., 5) in radians: (..., 4, 4)."""
    q = np.asarray(q, float)
    cos, sin = np.cos(q), np.sin(q)
    turn = np.zeros(q.shape + (4, 4))
    turn[..., 0, 0], turn[..., 0, 1] = cos, -sin
    turn[..., 1, 0], turn[..., 1, 1] = sin, cos
    turn[..., 2, 2] = turn[..., 3, 3] = 1.0
    T = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4))
    for i, fixed in enumerate(model().fixed):
        T = T @ fixed @ turn[..., i, :, :]
    return T


@lru_cache(maxsize=1)
def _gravity_data():
    import mujoco

    return mujoco.MjData(mujoco_model())


def gravity_torques(q, gripper: float = 0.0) -> np.ndarray:
    """Torque each arm joint must supply to hold the arm still at q (5,), in N m (model masses).
    Not for use from several threads at once."""
    import mujoco

    data = _gravity_data()
    data.qpos[:5] = q
    data.qpos[5] = gripper
    data.qvel[:] = 0
    mujoco.mj_forward(mujoco_model(), data)
    return data.qfrc_bias[:5].copy()


# ---- ticks <-> angles


@dataclass(frozen=True)
class JointMap:
    zero_ticks: np.ndarray  # (5,) tick at which each joint is at model angle 0
    signs: np.ndarray = field(default_factory=lambda: np.ones(5))  # +1: angle grows with ticks

    def angles(self, ticks) -> np.ndarray:
        """Ticks (..., 5) -> radians."""
        return self.signs * (np.asarray(ticks, float) - self.zero_ticks) * RAD_PER_TICK

    def ticks(self, angles) -> np.ndarray:
        """Radians (..., 5) -> ticks (not rounded)."""
        return self.zero_ticks + self.signs * np.asarray(angles, float) / RAD_PER_TICK

    def shifted(self, zero_offsets_deg) -> JointMap:
        """A copy whose zeros are moved by the given degrees: the same ticks then read as angles
        smaller by that much (times the sign)."""
        shift = np.asarray(zero_offsets_deg, float) / 360 * TICKS_PER_TURN
        return JointMap(self.zero_ticks + shift, self.signs)

    @classmethod
    def from_lerobot(cls, calibration: dict) -> JointMap:
        """What a LeRobot calibration file implies when LeRobot degrees are taken as model angles:
        zero in the middle of each joint's range."""
        middle = middle_ticks(calibration)
        return cls(np.array([middle[j] for j in ARM_JOINTS], float), np.ones(5))


def lerobot_degrees_to_ticks(calibration: dict, degrees: dict[str, float]) -> np.ndarray:
    """LeRobot joint values ("shoulder_pan" or "shoulder_pan.pos" keys, degrees) -> ticks (5,)."""
    middle = middle_ticks(calibration)
    get = lambda j: degrees[j] if j in degrees else degrees[f"{j}.pos"]
    return np.array([get(j) / LEROBOT_DEG_PER_TICK + middle[j] for j in ARM_JOINTS])


# ---- camera


@dataclass(frozen=True)
class CameraIntrinsics:
    size: tuple[int, int]  # width, height
    K: np.ndarray  # (3, 3)
    dist: np.ndarray  # OpenCV order: k1 k2 p1 p2 [k3 [k4 k5 k6]]

    @classmethod
    def nominal(cls, size=(640, 480), fovy_deg: float | None = None) -> CameraIntrinsics:
        """A distortion-free pinhole with the CAD model's field of view."""
        fovy = model().camera_fovy_deg if fovy_deg is None else fovy_deg
        f = size[1] / 2 / np.tan(np.radians(fovy) / 2)
        K = np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1.0]])
        return cls(tuple(size), K, np.zeros(5))

    def project(self, points) -> np.ndarray:
        """Points in the camera frame (..., 3) -> pixels (..., 2). Same model as cv2.projectPoints."""
        points = np.asarray(points, float)
        d = np.zeros(8)
        d[: len(self.dist)] = self.dist
        k1, k2, p1, p2, k3, k4, k5, k6 = d
        x, y = points[..., 0] / points[..., 2], points[..., 1] / points[..., 2]
        r2 = x * x + y * y
        radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        return np.stack([fx * xd + cx, fy * yd + cy], axis=-1)

    def to_json(self) -> dict:
        return {"size": list(self.size), "K": self.K.tolist(), "dist": self.dist.tolist()}

    @classmethod
    def from_json(cls, data: dict) -> CameraIntrinsics:
        return cls(tuple(data["size"]), np.array(data["K"], float), np.array(data["dist"], float))


@dataclass
class FixedCamera:
    """A camera that stands still next to the robot (the overhead "top" camera)."""

    T_base_camera: np.ndarray  # the camera in the robot's base frame (OpenCV axes)
    intrinsics: CameraIntrinsics
    info: dict = field(default_factory=dict)  # how well the fit knows it (see solve.py)

    def pixels(self, points) -> np.ndarray:
        """Points in the base frame (..., 3) -> pixels (..., 2)."""
        T = invert(self.T_base_camera)
        return self.intrinsics.project(np.asarray(points, float) @ T[:3, :3].T + T[:3, 3])

    def to_json(self) -> dict:
        return {
            "T_base_camera": np.round(self.T_base_camera, 9).tolist(),
            "intrinsics": self.intrinsics.to_json(),
            "info": self.info,
        }

    @classmethod
    def from_json(cls, data: dict) -> FixedCamera:
        return cls(
            np.array(data["T_base_camera"], float),
            CameraIntrinsics.from_json(data["intrinsics"]),
            data.get("info", {}),
        )


# ---- the calibrated arm


@dataclass
class Kinematics:
    joint_map: JointMap
    T_gripper_camera: np.ndarray = field(default_factory=lambda: model().T_gripper_camera.copy())
    intrinsics: CameraIntrinsics | None = None
    # The homing offsets in the servos when the zero ticks were measured. If the servos are ever
    # re-homed, every tick shifts and the zero ticks no longer apply.
    homing_offsets: dict[str, int] | None = None
    info: dict = field(default_factory=dict)
    calibrated: bool = False  # False: zeros merely assumed from the LeRobot file
    top_camera: FixedCamera | None = None  # the overhead camera, where it has been calibrated

    def angles(self, ticks) -> np.ndarray:
        return self.joint_map.angles(ticks)

    def gripper_pose(self, ticks) -> np.ndarray:
        """T_base_gripper for arm ticks (..., 5)."""
        return fk(self.joint_map.angles(ticks))

    def camera_pose(self, ticks) -> np.ndarray:
        return self.gripper_pose(ticks) @ self.T_gripper_camera

    def tcp(self, ticks) -> np.ndarray:
        """Position of the tool centre point between the jaws, base frame, (..., 3)."""
        return (self.gripper_pose(ticks) @ model().T_gripper_tcp)[..., :3, 3]

    def tip(self, ticks) -> np.ndarray:
        """Position of the tip of the fixed jaw, base frame, (..., 3)."""
        T = self.gripper_pose(ticks)
        return (T[..., :3, :3] @ model().tip_in_gripper[:, None])[..., 0] + T[..., :3, 3]

    # -- files

    def to_json(self) -> dict:
        return {
            "format": FORMAT,
            "model": MODEL_XML.name,
            "calibrated": self.calibrated,
            "joints": {
                j: {"zero_tick": round(float(z), 3), "sign": int(s)}
                for j, z, s in zip(ARM_JOINTS, self.joint_map.zero_ticks, self.joint_map.signs)
            },
            "homing_offsets": self.homing_offsets,
            "wrist_camera": {
                "T_gripper_camera": np.round(self.T_gripper_camera, 9).tolist(),
                "intrinsics": self.intrinsics.to_json() if self.intrinsics else None,
            },
            "top_camera": self.top_camera.to_json() if self.top_camera else None,
            "info": self.info,
        }

    @classmethod
    def from_json(cls, data: dict) -> Kinematics:
        if data.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file (format: {data.get('format')!r})")
        joints, camera = data["joints"], data["wrist_camera"]
        return cls(
            joint_map=JointMap(
                np.array([joints[j]["zero_tick"] for j in ARM_JOINTS], float),
                np.array([joints[j]["sign"] for j in ARM_JOINTS], float),
            ),
            T_gripper_camera=np.array(camera["T_gripper_camera"], float),
            intrinsics=CameraIntrinsics.from_json(camera["intrinsics"])
            if camera["intrinsics"]
            else None,
            homing_offsets=data.get("homing_offsets"),
            info=data.get("info", {}),
            calibrated=bool(data.get("calibrated", True)),
            top_camera=FixedCamera.from_json(data["top_camera"])
            if data.get("top_camera")
            else None,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> Kinematics:
        return cls.from_json(json.loads(Path(path).read_text()))

    @classmethod
    def from_lerobot(cls, calibration: dict) -> Kinematics:
        """Uncalibrated: zeros in the middle of each range, the camera where the CAD model has it."""
        return cls(
            joint_map=JointMap.from_lerobot(calibration),
            homing_offsets={m: int(c.homing_offset) for m, c in calibration.items()},
        )

    @classmethod
    def for_setup(cls, cfg) -> Kinematics:
        """The setup's kinematics file when it has one, otherwise what its LeRobot file implies."""
        from _lerobot_io import load_calibration
        from _session import kinematics_file

        path = kinematics_file(cfg)
        if path.is_file():
            return cls.load(path)
        return cls.from_lerobot(load_calibration(cfg.calibration_file))
