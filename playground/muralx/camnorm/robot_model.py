"""The SO-101 MuJoCo model: base footprint, joint mapping, forward kinematics and arm silhouettes.

Uses TheRobotStudio's ``so101_new_calib.xml`` (fetched once into ``outputs/camnorm/SO-ARM100``, like
``shared/vr_teleop`` does for the URDF). World frame = robot base frame; MuJoCo works in metres, camnorm in mm.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
SO_ARM_DIR = REPO / "outputs" / "camnorm" / "SO-ARM100"
MODEL_DIR = SO_ARM_DIR / "Simulation" / "SO101"
SO_ARM_REPO = "https://github.com/TheRobotStudio/SO-ARM100"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _mujoco():
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco

    return mujoco


def ensure_model(variant: str = "so101_new_calib.xml") -> Path:
    """Path to the MJCF, cloning TheRobotStudio/SO-ARM100 (Simulation/SO101 only) on first use."""
    path = MODEL_DIR / variant
    if not path.exists():
        SO_ARM_DIR.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", SO_ARM_REPO,
                        str(SO_ARM_DIR)], check=True)
        subprocess.run(["git", "-C", str(SO_ARM_DIR), "sparse-checkout", "set", "Simulation/SO101"], check=True)
    return path


@dataclass(frozen=True)
class JointMap:
    """LeRobot joint readings -> model joint angles (radians): q = sign * radians(deg) + offset.

    The gripper reads 0-100 (% open) in LeRobot and maps linearly onto the model's gripper range. The defaults assume
    TheRobotStudio's "new calib" model shares LeRobot's zero (middle of range) and signs. That assumption must be
    checked on a real arm: the calibration check image overlays the rendered arm on the camera frames.
    """

    sign: tuple[float, ...] = (1.0, 1.0, 1.0, 1.0, 1.0)
    offset_rad: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    gripper_range_rad: tuple[float, float] = (-0.17453297762778586, 1.7453291995659765)

    def to_qpos(self, joints: dict[str, float]) -> np.ndarray:
        """Accepts LeRobot keys ("shoulder_pan.pos") or bare names. Returns 6 model joint angles."""
        def get(name: str) -> float:
            for k in (f"{name}.pos", name):
                if k in joints:
                    return float(joints[k])
            raise KeyError(f"missing joint {name!r} in {sorted(joints)}")

        q = [self.sign[i] * np.radians(get(n)) + self.offset_rad[i] for i, n in enumerate(JOINTS[:5])]
        lo, hi = self.gripper_range_rad
        q.append(lo + (hi - lo) * np.clip(get("gripper"), 0.0, 100.0) / 100.0)
        return np.asarray(q)

    def from_qpos(self, q: np.ndarray) -> dict[str, float]:
        """Inverse of to_qpos (used by the simulation to produce encoder readings)."""
        out = {f"{n}.pos": float(np.degrees((q[i] - self.offset_rad[i]) / self.sign[i]))
               for i, n in enumerate(JOINTS[:5])}
        lo, hi = self.gripper_range_rad
        out["gripper.pos"] = float((q[5] - lo) / (hi - lo) * 100.0)
        return out


def base_footprint_mm(variant: str = "so101_new_calib.xml") -> tuple[np.ndarray, float]:
    """Convex outline of the base where it touches the table (base frame, mm) and the table height (mm)."""
    mujoco = _mujoco()
    m = mujoco.MjModel.from_xml_path(str(ensure_model(variant)))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    b = m.body("base").id
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    p = np.concatenate(pts) * 1000.0
    z0 = float(p[:, 2].min())
    bottom = p[p[:, 2] < z0 + 3.0][:, :2]
    hull = cv2.convexHull(bottom.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    return hull, z0


def opencv_to_mujoco_camera(R_cam_from_base: np.ndarray, t_cam_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV extrinsics (x_cam = R x_base + t, mm) -> MuJoCo camera position (m) and orientation matrix (world)."""
    pos_m = (-R_cam_from_base.T @ np.asarray(t_cam_mm, dtype=np.float64).reshape(3)) / 1000.0
    # OpenCV camera axes: x right, y down, z forward. MuJoCo: x right, y up, looks along -z.
    R_world_cam = R_cam_from_base.T @ np.diag([1.0, -1.0, -1.0])
    return pos_m, R_world_cam


@dataclass
class ArmModel:
    """Forward kinematics and silhouette rendering for one image size."""

    width: int = 640
    height: int = 480
    variant: str = "so101_new_calib.xml"
    joint_map: JointMap = field(default_factory=JointMap)

    def __post_init__(self) -> None:
        mujoco = _mujoco()
        self._mj = mujoco
        spec = mujoco.MjSpec.from_file(str(ensure_model(self.variant)))
        spec.visual.global_.offwidth = max(self.width, 640)
        spec.visual.global_.offheight = max(self.height, 480)
        spec.worldbody.add_camera(name="camnorm_view", pos=[1, 0, 1])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self._cam = self.model.camera("camnorm_view").id
        self._renderer = None
        self._rgb_renderer = None

    def set_qpos(self, q: np.ndarray) -> None:
        for i, name in enumerate(JOINTS):
            self.data.qpos[self.model.joint(name).qposadr[0]] = q[i]
        self._mj.mj_kinematics(self.model, self.data)

    def body_rotation(self, q: np.ndarray, body: str = "gripper") -> np.ndarray:
        """Orientation of a body in the base frame at joint angles q."""
        self.set_qpos(q)
        return self.data.xmat[self.model.body(body).id].reshape(3, 3).copy()

    def silhouette(self, q: np.ndarray, K: np.ndarray, R_cam_from_base: np.ndarray, t_cam_mm: np.ndarray) -> np.ndarray:
        """Arm mask (uint8 0/255) as seen by an undistorted pinhole camera with intrinsics K and OpenCV extrinsics."""
        return self.render(q, K, R_cam_from_base, t_cam_mm, rgb=False)[1]

    def render(self, q: np.ndarray, K: np.ndarray, R_cam_from_base: np.ndarray, t_cam_mm: np.ndarray,
               rgb: bool = True) -> tuple[np.ndarray | None, np.ndarray]:
        """(RGB image or None, arm mask uint8 0/255) through an undistorted pinhole camera (K, OpenCV extrinsics)."""
        mujoco = self._mj
        self.set_qpos(q)
        pos, R = opencv_to_mujoco_camera(R_cam_from_base, t_cam_mm)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.reshape(-1))
        self.model.cam_pos[self._cam] = pos
        self.model.cam_quat[self._cam] = quat
        fy = float(K[1, 1])
        self.model.cam_fovy[self._cam] = np.degrees(2.0 * np.arctan(self.height / 2.0 / fy))
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
            self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(self.data, camera=self._cam)
        seg = self._renderer.render()
        geom = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] >= 0)
        mask = np.where(geom, 255, 0).astype(np.uint8)
        # MuJoCo renders a centred principal point with f = fy; warp exactly onto K.
        K_mj = np.array([[fy, 0.0, self.width / 2.0 - 0.5], [0.0, fy, self.height / 2.0 - 0.5], [0.0, 0.0, 1.0]])
        Hk = K @ np.linalg.inv(K_mj)
        size = (self.width, self.height)
        mask = cv2.warpPerspective(mask, Hk, size, flags=cv2.INTER_NEAREST)
        img = None
        if rgb:
            if self._rgb_renderer is None:
                self._rgb_renderer = mujoco.Renderer(self.model, self.height, self.width)
            self._rgb_renderer.update_scene(self.data, camera=self._cam)
            img = cv2.warpPerspective(self._rgb_renderer.render(), Hk, size, flags=cv2.INTER_LINEAR)
        return img, mask

    def close(self) -> None:
        for r in (self._renderer, self._rgb_renderer):
            if r is not None:
                r.close()
        self._renderer = self._rgb_renderer = None
