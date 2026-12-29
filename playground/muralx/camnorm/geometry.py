"""Lens calibration, sheet pose, and the per-camera canonical maps.

Every canonical map is built backwards: for each canonical output pixel we compute where it comes from in the rig's
*raw, distorted* frame, so undistortion, the geometric correction, the crop and the resize are a single exact
``cv2.remap``. Frames are rendered with that one table at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import board as board_mod
from .spec import BoardSpec


@dataclass
class Intrinsics:
    K: np.ndarray  # 3x3
    D: np.ndarray  # distortion coefficients, OpenCV order
    size: tuple[int, int]  # (width, height) of the raw frames
    rms_px: float = 0.0


def calibrate_intrinsics(images: list[np.ndarray], spec: BoardSpec, min_corners: int = 12,
                         rational: bool = False) -> Intrinsics:
    """Lens calibration from 10+ views of the sheet at varied angles and distances."""
    obj_all = board_mod.make_board(spec).getChessboardCorners()
    obj_pts, img_pts = [], []
    for img in images:
        ids, px = board_mod.detect(img, spec)
        if len(ids) >= min_corners:
            obj_pts.append(obj_all[ids].astype(np.float32).reshape(-1, 1, 3))
            img_pts.append(px.astype(np.float32).reshape(-1, 1, 2))
    if len(obj_pts) < 4:
        raise ValueError(f"lens calibration needs at least 4 usable sheet views, got {len(obj_pts)} "
                         f"(a view is usable with >= {min_corners} corners)")
    h, w = images[0].shape[:2]
    # k3 is left out of the default model: with views that do not reach the image corners it extrapolates wildly
    # there. Wide-angle lenses should use the rational model (more views needed).
    flags = cv2.CALIB_RATIONAL_MODEL if rational else cv2.CALIB_FIX_K3
    rms, K, D, _, _ = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None, flags=flags)
    return Intrinsics(K=K, D=D.reshape(-1), size=(w, h), rms_px=float(rms))


@dataclass
class BoardPose:
    R: np.ndarray  # board -> camera rotation
    t: np.ndarray  # board -> camera translation (mm)
    rms_px: float
    n: int


def board_pose(ids: np.ndarray, px: np.ndarray, spec: BoardSpec, intr: Intrinsics) -> BoardPose:
    """Pose of the sheet in the camera from detected corners (raw, distorted pixels)."""
    obj = board_mod.make_board(spec).getChessboardCorners()[ids].astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, px, intr.K, intr.D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("solvePnP failed on the sheet")
    proj, _ = cv2.projectPoints(obj, rvec, tvec, intr.K, intr.D)
    rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - px) ** 2, axis=1))))
    return BoardPose(R=cv2.Rodrigues(rvec)[0], t=tvec.reshape(3), rms_px=rms, n=len(ids))


def undistort_px(px: np.ndarray, intr: Intrinsics) -> np.ndarray:
    """Raw pixel positions -> positions in the ideal pinhole image with the same K."""
    return cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), intr.K, intr.D, P=intr.K).reshape(-1, 2)


def fit_homography(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Homography src -> dst (RANSAC, then least squares on the inliers) and its rms error in dst pixels."""
    if len(src) < 4:
        raise ValueError("need at least 4 corresponding points")
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    if H is None:
        raise ValueError("homography fit failed")
    keep = inl.reshape(-1).astype(bool)
    H, _ = cv2.findHomography(src[keep], dst[keep], 0)
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    return H, float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))


def canonical_wrist_K(size: tuple[int, int], fov_diag_deg: float) -> np.ndarray:
    """Pinhole intrinsics with the given diagonal field of view, square pixels, centred principal point."""
    w, h = size
    f = (np.hypot(w, h) / 2.0) / np.tan(np.radians(fov_diag_deg) / 2.0)
    return np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])


def _grid(size: tuple[int, int]) -> np.ndarray:
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    return np.stack([xs.ravel(), ys.ravel(), np.ones(w * h)], axis=0)  # 3 x N homogeneous


def _rays_to_raw(rays: np.ndarray, intr: Intrinsics, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Camera rays (3 x N, rig camera frame) -> raw pixel maps (float32) and the fraction landing inside the frame."""
    w, h = size
    behind = rays[2] <= 1e-9
    pts = (rays / np.where(behind, 1.0, rays[2])).T.copy()
    pts[:, 2] = 1.0
    raw, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), intr.K, intr.D)
    raw = raw.reshape(-1, 2)
    raw[behind] = -1e6
    rw, rh = intr.size
    inside = (raw[:, 0] >= 0) & (raw[:, 0] <= rw - 1) & (raw[:, 1] >= 0) & (raw[:, 1] <= rh - 1) & ~behind
    mx = raw[:, 0].reshape(h, w).astype(np.float32)
    my = raw[:, 1].reshape(h, w).astype(np.float32)
    return mx, my, float(inside.mean())


def top_map(H_und_to_canon: np.ndarray, intr: Intrinsics, out_size: tuple[int, int]):
    """Maps for the overhead camera: canonical pixel -> H^-1 -> rig undistorted pixel -> raw pixel."""
    und = np.linalg.inv(H_und_to_canon) @ _grid(out_size)
    rays = np.linalg.inv(intr.K) @ und
    return _rays_to_raw(rays, intr, out_size)


def wrist_map(R_rig_to_canon: np.ndarray, K_canon: np.ndarray, intr: Intrinsics, out_size: tuple[int, int]):
    """Maps for the wrist camera: canonical pixel -> canonical ray -> rotate into the rig camera -> raw pixel."""
    rays_canon = np.linalg.inv(K_canon) @ _grid(out_size)
    rays_rig = R_rig_to_canon.T @ rays_canon
    return _rays_to_raw(rays_rig, intr, out_size)


def canon_to_undistorted(H_und_to_canon: np.ndarray, out_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Maps from canonical pixels into the rig's *undistorted* image (for images rendered by a pinhole model)."""
    und = np.linalg.inv(H_und_to_canon) @ _grid(out_size)
    und = und[:2] / und[2]
    w, h = out_size
    return und[0].reshape(h, w).astype(np.float32), und[1].reshape(h, w).astype(np.float32)


def rotation_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def fixed_point_maps(mx: np.ndarray, my: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert float maps to OpenCV's fixed-point form: faster remap, still deterministic."""
    return cv2.convertMaps(mx, my, cv2.CV_16SC2)
