"""Measurements shared by profile creation and rig calibration (both are "calibrate a rig"; the profile is just the
first rig, frozen)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np

from . import board as board_mod
from . import geometry
from .spec import BoardSpec, CardSpec, StepSettings, TemplateSpec


class CalibrationError(ValueError):
    """A calibration or profile check failed; the message says what to change."""


def intrinsics(folder, camera: str, board: BoardSpec, steps: StepSettings) -> geometry.Intrinsics:
    given = folder.meta.get("intrinsics", {}).get(camera)
    if given:
        size = tuple(folder.meta["size"])
        return geometry.Intrinsics(K=np.asarray(given["K"], float), D=np.asarray(given["D"], float), size=size)
    images = folder.intrinsics_images(camera)
    if not images:
        raise CalibrationError(f"no intrinsics_{camera}/*.png views and no known intrinsics in meta.json")
    try:
        return geometry.calibrate_intrinsics(images, board, steps.min_corners, rational=bool(
            folder.meta.get("rational_lens", {}).get(camera, False)))
    except ValueError as e:
        raise CalibrationError(f"{camera} lens calibration: {e}") from e


def detect_sheet(img: np.ndarray, camera: str, board: BoardSpec, steps: StepSettings):
    ids, px = board_mod.detect(img, board)
    if len(ids) < steps.min_corners:
        raise CalibrationError(f"{camera}: only {len(ids)} sheet corners found (need {steps.min_corners}); make sure "
                               f"the whole sheet is visible, well lit and not blurred")
    return ids, px


def base_board_transforms(template: TemplateSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R, t) board -> base (mm), and the 3x3 table-plane affine base (x, y) -> board (x, y)."""
    R, t = board_mod.board_to_base(template)
    Rt2 = R.T[:2, :2]
    A = np.eye(3)
    A[:2, :2] = Rt2
    A[:2, 2] = -Rt2 @ t[:2]
    return R, t, A


def camera_from_base(pose: geometry.BoardPose, template: TemplateSpec) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV extrinsics base -> camera (R, t in mm) from the sheet pose and the template."""
    R, t, _ = base_board_transforms(template)
    R_cb = pose.R @ R.T
    return R_cb, pose.t - R_cb @ t


def wrist_mount(pose: geometry.BoardPose, template: TemplateSpec, gripper_rot: np.ndarray) -> np.ndarray:
    """Camera orientation relative to the gripper: M = R_base<-gripper^T . R_base<-camera."""
    R_cam_from_base, _ = camera_from_base(pose, template)
    return gripper_rot.T @ R_cam_from_base.T


def board_points_3d(pts_mm: np.ndarray) -> np.ndarray:
    return np.c_[np.asarray(pts_mm, float).reshape(-1, 2), np.zeros(len(pts_mm))]


def patches_top(card: CardSpec, H_board_to_canon: np.ndarray) -> tuple[np.ndarray, int]:
    """Patch centres in the canonical overhead view, and the sampling half-size in pixels."""
    c = np.asarray(card.patch_centres_board_mm(), float)
    px = cv2.perspectiveTransform(c.reshape(-1, 1, 2), H_board_to_canon).reshape(-1, 2)
    d = cv2.perspectiveTransform((c[:1] + [[card.sample_mm, 0.0]]).reshape(-1, 1, 2), H_board_to_canon).reshape(2)
    return px, max(1, int(np.linalg.norm(d - px[0]) / 2))


def patches_wrist(card: CardSpec, pose: geometry.BoardPose, R_rig_to_canon: np.ndarray, K_canon: np.ndarray) -> tuple[np.ndarray, int]:
    """Patch centres in the canonical wrist view (through the rig's board pose), and the sampling half-size."""
    c = np.asarray(card.patch_centres_board_mm(), float)
    pts = np.r_[c, c[:1] + [[card.sample_mm, 0.0]]]
    cam = board_points_3d(pts) @ pose.R.T + pose.t
    canon = (K_canon @ R_rig_to_canon @ cam.T).T
    canon = canon[:, :2] / canon[:, 2:3]
    return canon[:-1], max(1, int(np.linalg.norm(canon[-1] - canon[0]) / 2))


def codec_roundtrip(frames: list[np.ndarray], fps: int = 30) -> list[np.ndarray]:
    """Encode and decode frames with LeRobot's own default video encoder, so they carry the same codec artefacts as
    recorded datasets."""
    import av
    from lerobot.datasets.video_utils import encode_video_frames

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i, f in enumerate(frames):
            cv2.imwrite(str(d / f"frame-{i:06d}.png"), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        encode_video_frames(d, d / "v.mp4", fps, overwrite=True)
        with av.open(str(d / "v.mp4")) as c:
            out = [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]
    if len(out) != len(frames):
        raise RuntimeError(f"codec round trip returned {len(out)} frames for {len(frames)}")
    return out
