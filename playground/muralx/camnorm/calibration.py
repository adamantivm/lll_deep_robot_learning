"""Rig calibration: one rig's measured values for one profile version, computed from a capture folder.

Saved as ``<name>.json`` plus ``<name>.plate_top.png`` (the clean background plate) next to it, and check images in
``<name>.check/``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import colour, geometry, masks, measure
from . import robot_model as rm
from .board import corner_points_mm
from .folder import CaptureFolder, read_rgb, write_rgb
from .measure import CalibrationError
from .pipeline import Pipeline
from .profile import Profile


@dataclass
class RigCalibration:
    profile_name: str
    profile_version: int
    profile_hash: str
    rig: str
    devices: dict[str, str]
    raw_size: tuple[int, int]
    top_K: np.ndarray
    top_D: np.ndarray
    H_top: np.ndarray  # rig undistorted top px -> canonical top px
    top_R_cam_from_base: np.ndarray
    top_t_cam_mm: np.ndarray
    wrist_K: np.ndarray
    wrist_D: np.ndarray
    R_wrist: np.ndarray  # rig wrist camera -> canonical wrist camera rotation
    M_wrist: np.ndarray  # rig wrist camera orientation relative to the gripper
    colour_top: np.ndarray  # 3x4
    colour_wrist: np.ndarray
    controls: dict[str, dict[str, int]] = field(default_factory=dict)
    unlocked: dict[str, list[str]] = field(default_factory=dict)
    acceptance: dict[str, float] = field(default_factory=dict)
    created: str = ""
    path: Path | None = None  # where it was loaded from (not serialized)

    def intr(self, camera: str) -> geometry.Intrinsics:
        K, D = (self.top_K, self.top_D) if camera == "top" else (self.wrist_K, self.wrist_D)
        return geometry.Intrinsics(K=K, D=D, size=tuple(self.raw_size))

    def to_json(self) -> dict[str, Any]:
        out = {}
        for k, v in self.__dict__.items():
            if k == "path":
                continue
            out[k] = v.tolist() if isinstance(v, np.ndarray) else (list(v) if isinstance(v, tuple) else v)
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any], path: Path | None = None) -> "RigCalibration":
        a = lambda k: np.asarray(d[k], dtype=np.float64)  # noqa: E731
        return cls(
            profile_name=d["profile_name"], profile_version=int(d["profile_version"]),
            profile_hash=d["profile_hash"], rig=d["rig"], devices=d.get("devices", {}),
            raw_size=tuple(d["raw_size"]), top_K=a("top_K"), top_D=a("top_D"), H_top=a("H_top"),
            top_R_cam_from_base=a("top_R_cam_from_base"), top_t_cam_mm=a("top_t_cam_mm"),
            wrist_K=a("wrist_K"), wrist_D=a("wrist_D"), R_wrist=a("R_wrist"), M_wrist=a("M_wrist"),
            colour_top=a("colour_top"), colour_wrist=a("colour_wrist"), controls=d.get("controls", {}),
            unlocked=d.get("unlocked", {}), acceptance=d.get("acceptance", {}), created=d.get("created", ""),
            path=path,
        )

    def plate_path(self) -> Path | None:
        return None if self.path is None else self.path.with_suffix(".plate_top.png")

    def load_plate(self) -> np.ndarray | None:
        p = self.plate_path()
        return read_rgb(p) if p is not None and p.exists() else None

    def save(self, path: str | Path, plate: np.ndarray | None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1, sort_keys=True) + "\n")
        self.path = path
        if plate is not None:
            write_rgb(self.plate_path(), plate)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RigCalibration":
        path = Path(path)
        return cls.from_json(json.loads(path.read_text()), path=path)

    @property
    def hash(self) -> str:
        """Identifies this exact calibration, plate included."""
        h = hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode())
        p = self.plate_path()
        if p is not None and p.exists():
            h.update(p.read_bytes())
        return h.hexdigest()[:16]

    def check_profile(self, profile: Profile) -> None:
        if (self.profile_name, self.profile_version) != (profile.name, profile.version):
            raise CalibrationError(f"rig calibration is for profile {self.profile_name}_v{self.profile_version}, "
                                   f"not {profile.id}; recalibrate this rig for {profile.id}")
        if self.profile_hash != profile.hash:
            raise CalibrationError(f"rig calibration was made against a different {profile.id} "
                                   f"(hash {self.profile_hash} != {profile.hash}); recalibrate")


def calibrate(folder: CaptureFolder, profile: Profile, out_path: str | Path, arm: rm.ArmModel | None = None,
              allow_unlocked: bool = False, codec_roundtrip: bool = True) -> RigCalibration:
    """Calibrate a rig for a profile from its capture folder. Writes the calibration, plate and check images."""
    s, board = profile.steps, profile.board
    meta = folder.meta
    unlocked = meta.get("unlocked", {})
    if s.camera_lock and any(unlocked.values()) and not allow_unlocked:
        raise CalibrationError(f"camera controls could not be locked: {unlocked}; pass --allow-unlocked to accept "
                               "(it is recorded in the calibration)")
    acc: dict[str, float] = {}

    # Overhead geometry.
    intr_t = measure.intrinsics(folder, "top", board, s)
    sheet_t = folder.sheet("top")
    ids, px = measure.detect_sheet(sheet_t, "top", board, s)
    pose_t = geometry.board_pose(ids, px, board, intr_t)
    if pose_t.rms_px > s.max_reprojection_px:
        raise CalibrationError(f"top: sheet reprojection error {pose_t.rms_px:.2f} px > {s.max_reprojection_px}; "
                               "recalibrate the lens (more varied sheet views) or check the sheet is flat")
    ref = dict(zip(profile.ref_ids.tolist(), profile.ref_canon_px))
    common = [i for i, cid in enumerate(ids) if int(cid) in ref]
    if len(common) < s.min_corners:
        raise CalibrationError(f"top: only {len(common)} sheet corners shared with the reference view")
    und = geometry.undistort_px(px[common], intr_t)
    H_top, rms_h = geometry.fit_homography(und, np.array([ref[int(ids[i])] for i in common]))
    _, _, cov_t = geometry.top_map(H_top, intr_t, profile.top_size)
    acc.update(top_lens_rms_px=intr_t.rms_px, top_sheet_rms_px=pose_t.rms_px, top_homography_rms_px=rms_h,
               top_coverage=cov_t)
    if cov_t < 0.999:
        raise CalibrationError(_coverage_message(H_top, intr_t, profile.top_size, cov_t))
    R_cb, t_cb = measure.camera_from_base(pose_t, profile.template)

    # Wrist geometry through forward kinematics: the hand-placed pose cancels out.
    arm = arm or rm.ArmModel(*intr_t.size, joint_map=profile.joint_map)
    intr_w = measure.intrinsics(folder, "wrist", board, s)
    ids_w, px_w = measure.detect_sheet(folder.sheet("wrist"), "wrist", board, s)
    pose_w = geometry.board_pose(ids_w, px_w, board, intr_w)
    if pose_w.rms_px > s.max_reprojection_px:
        raise CalibrationError(f"wrist: sheet reprojection error {pose_w.rms_px:.2f} px > {s.max_reprojection_px}")
    joints_w = meta["joints_wrist"]
    dev = max(abs(float(joints_w[k]) - profile.wrist_pose[k]) for k in profile.wrist_pose if not k.startswith("gripper"))
    if dev > profile.wrist_pose_tolerance_deg:
        raise CalibrationError(f"wrist: arm is {dev:.1f} deg from the profile's wrist calibration pose (tolerance "
                               f"{profile.wrist_pose_tolerance_deg}); move it closer to {profile.wrist_pose}")
    M = measure.wrist_mount(pose_w, profile.template, arm.body_rotation(profile.joint_map.to_qpos(joints_w)))
    R_w = profile.M_ref.T @ M
    _, _, cov_w = geometry.wrist_map(R_w, profile.K_wrist, intr_w, profile.wrist_size)
    acc.update(wrist_lens_rms_px=intr_w.rms_px, wrist_sheet_rms_px=pose_w.rms_px, wrist_pose_dev_deg=dev,
               wrist_mount_diff_deg=geometry.rotation_angle_deg(R_w), wrist_coverage=cov_w)
    if cov_w < 0.999:
        raise CalibrationError(f"wrist: the lens covers only {cov_w:.1%} of the profile's {profile.wrist_fov_deg} deg "
                               "view; this camera is too narrow (or mounted too far off) for this profile")

    calib = RigCalibration(
        profile_name=profile.name, profile_version=profile.version, profile_hash=profile.hash,
        rig=str(meta.get("rig", "")), devices=meta.get("devices", {}), raw_size=tuple(intr_t.size),
        top_K=intr_t.K, top_D=intr_t.D, H_top=H_top, top_R_cam_from_base=R_cb, top_t_cam_mm=t_cb,
        wrist_K=intr_w.K, wrist_D=intr_w.D, R_wrist=R_w, M_wrist=M,
        colour_top=np.hstack([np.eye(3), np.zeros((3, 1))]), colour_wrist=np.hstack([np.eye(3), np.zeros((3, 1))]),
        controls=meta.get("controls", {}), unlocked=unlocked, created=_dt.date.today().isoformat(),
    )

    # Colour: fit after geometry, against the reference patches.
    geo = Pipeline(profile, calib, plate=None)
    can_t = geo.process(sheet_t, "top", upto="geometry")
    can_w = geo.process(folder.sheet("wrist"), "wrist", upto="geometry")
    H_board_to_canon, _ = geometry.fit_homography(corner_points_mm(board)[ids[common]],
                                                  np.array([ref[int(ids[i])] for i in common]))
    pt, ht = measure.patches_top(profile.card, H_board_to_canon)
    pw, hw = measure.patches_wrist(profile.card, pose_w, R_w, profile.K_wrist)
    for cam, img, pts, half, target in (("top", can_t, pt, ht, profile.ref_patches_top),
                                        ("wrist", can_w, pw, hw, profile.ref_patches_wrist)):
        if not s.colour:
            break
        src = colour.sample_patches(img, pts, half)
        clipped = np.nan_to_num(src, nan=0.0).max(axis=1) >= 250  # off-image patches (NaN) are not clipped
        acc[f"{cam}_clipped_patches"] = int(clipped.sum())
        if clipped.sum() > 3:
            raise CalibrationError(f"{cam}: {int(clipped.sum())} colour card patches are clipped (over-exposed); "
                                   "lower the exposure (or the light) and recapture the sheet")
        src = np.where(clipped[:, None], np.nan, src)  # a clipped patch would bias the fit
        Mc = colour.fit(src, target, linear=s.colour_linear)
        ok = ~np.isnan(src).any(axis=1)
        err = colour.mean_error(colour.apply_to_colours(src[ok], Mc, s.colour_linear), target[ok])
        acc[f"{cam}_colour_error"] = err
        if err > s.max_colour_error:
            raise CalibrationError(f"{cam}: colour error after correction {err:.1f} > {s.max_colour_error}; check "
                                   "the card sits in its outline, is evenly lit and is the profile's card model "
                                   "(or set steps.colour_linear = true)")
        setattr(calib, f"colour_{cam}", Mc)

    # Background plate: poses through the codec, geometry + colour, median over arm-free poses only.
    plate = None
    out_path = Path(out_path)
    check = out_path.with_suffix(".check")
    check.mkdir(parents=True, exist_ok=True)
    if s.background_mask:
        frames_raw, joints = folder.poses()
        if codec_roundtrip:
            frames_raw = measure.codec_roundtrip(frames_raw)
        col = Pipeline(profile, calib, plate=None)
        frames = np.stack([col.process(f, "top", upto="colour") for f in frames_raw])
        ux, uy = geometry.canon_to_undistorted(H_top, profile.top_size)
        arm_masks = []
        for jt in joints:
            sil = arm.silhouette(profile.joint_map.to_qpos(jt), intr_t.K, R_cb, t_cb)
            can = cv2.remap(sil, ux, uy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
            arm_masks.append(masks.dilate(can, s.arm_mask_dilate_px))
        arm_masks = np.stack(arm_masks)
        care = col.region & ~col.keep
        plate, count, uncovered = masks.clean_plate(frames, arm_masks, care, s.min_arm_free_poses)
        acc["uncovered_fraction"] = float(uncovered.sum() / max(1, care.sum()))
        _write_overlay(check / "arm_silhouettes.png", frames[0], arm_masks[0])
        cov_img = np.dstack([np.clip(count * 40, 0, 255)] * 3).astype(np.uint8)
        cov_img[uncovered] = (255, 0, 0)
        write_rgb(check / "pose_coverage.png", cov_img)
        if uncovered.any():
            raise CalibrationError(
                f"background: {uncovered.sum()} pixels are hidden by the arm in all but "
                f"{s.min_arm_free_poses - 1} pose(s); red in {check / 'pose_coverage.png'}. Add a pose with the arm "
                "away from the red area. If the red area hugs the base (the arm always covers it) or lies behind it "
                "(the arm always hides it from the camera), extend keep_mm or shrink region_mm in the profile")
    calib.acceptance = acc
    calib.save(out_path, plate)

    # Check images: this rig's canonical views blended over the reference.
    final = Pipeline(profile, calib)
    ref_top, ref_wrist = Profile.reference_images(_profile_dir(profile))
    for cam, raw, ref_img in (("top", sheet_t, ref_top), ("wrist", folder.sheet("wrist"), ref_wrist)):
        mine = final.process(raw, cam, upto="colour")
        write_rgb(check / f"{cam}_canonical.png", mine)
        if ref_img is not None and ref_img.shape == mine.shape:
            write_rgb(check / f"{cam}_vs_reference.png", cv2.addWeighted(mine, 0.5, ref_img, 0.5, 0))
    return calib


def _profile_dir(profile: Profile) -> Path:
    from .profile import PROFILES_DIR

    return Path(getattr(profile, "_dir", PROFILES_DIR / profile.id))


def _write_overlay(path: Path, img: np.ndarray, mask: np.ndarray) -> None:
    out = img.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    write_rgb(path, out)


def _coverage_message(H: np.ndarray, intr: geometry.Intrinsics, size: tuple[int, int], cov: float) -> str:
    mx, my, _ = geometry.top_map(H, intr, size)
    w, h = intr.size
    side = []
    if (mx < 0).any():
        side.append("left")
    if (mx > w - 1).any():
        side.append("right")
    if (my < 0).any():
        side.append("top")
    if (my > h - 1).any():
        side.append("bottom")
    return (f"top: the camera sees only {cov:.1%} of the canonical view; it is missing on the {', '.join(side)} side "
            f"of the camera image. Move or angle the camera so more of that side is in view")
