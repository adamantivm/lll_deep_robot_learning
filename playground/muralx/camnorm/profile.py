"""The profile: the frozen, versioned canonical view, created once from a reference capture.

A profile directory holds ``profile.json`` (everything the pipeline and calibration need; its hash identifies the
profile) plus ``reference_top.png`` / ``reference_wrist.png`` for the visual check images.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import colour, geometry, measure
from . import robot_model as rm
from .folder import CaptureFolder, read_rgb, write_rgb
from .spec import BoardSpec, CardSpec, StepSettings, TemplateSpec, from_dict, to_dict

PROFILES_DIR = Path(__file__).resolve().parent / "profiles"


def _arr(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


@dataclass
class Profile:
    name: str
    version: int
    board: BoardSpec
    card: CardSpec
    template: TemplateSpec
    steps: StepSettings
    joint_map: rm.JointMap
    region_mm: np.ndarray  # (N, 2) base-frame table polygon; outside is greyed
    keep_mm: np.ndarray  # (N, 2) base-frame polygon never greyed by the background mask
    top_size: tuple[int, int]
    H_base_to_canon: np.ndarray  # table plane (base mm) -> canonical top px
    H_board_to_canon: np.ndarray  # board mm -> canonical top px
    ref_ids: np.ndarray  # sheet corner ids seen by the reference top camera
    ref_canon_px: np.ndarray  # their canonical positions (N, 2)
    wrist_size: tuple[int, int]
    wrist_fov_deg: float
    K_wrist: np.ndarray  # canonical wrist intrinsics
    M_ref: np.ndarray  # reference wrist camera orientation relative to the gripper
    wrist_pose: dict[str, float]  # joint readings of the wrist calibration pose (LeRobot keys)
    wrist_pose_tolerance_deg: float
    ref_patches_top: np.ndarray  # (P, 3) colour card patches, 0-255
    ref_patches_wrist: np.ndarray
    reference_rig: str = ""
    created: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.name}_v{self.version}"

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in self.__dict__.items():
            if k.startswith("_"):
                continue
            if isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif hasattr(v, "__dataclass_fields__"):
                out[k] = to_dict(v)
            else:
                out[k] = to_dict(v)
        return out

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> "Profile":
        d = dict(d)
        return cls(
            name=d["name"], version=int(d["version"]),
            board=from_dict(BoardSpec, d["board"]), card=from_dict(CardSpec, d["card"]),
            template=from_dict(TemplateSpec, d["template"]), steps=from_dict(StepSettings, d["steps"]),
            joint_map=from_dict(rm.JointMap, d["joint_map"]),
            region_mm=_arr(d["region_mm"]).reshape(-1, 2), keep_mm=_arr(d["keep_mm"]).reshape(-1, 2),
            top_size=tuple(d["top_size"]), H_base_to_canon=_arr(d["H_base_to_canon"]),
            H_board_to_canon=_arr(d["H_board_to_canon"]), ref_ids=np.asarray(d["ref_ids"], np.int32),
            ref_canon_px=_arr(d["ref_canon_px"]).reshape(-1, 2), wrist_size=tuple(d["wrist_size"]),
            wrist_fov_deg=float(d["wrist_fov_deg"]), K_wrist=_arr(d["K_wrist"]), M_ref=_arr(d["M_ref"]),
            wrist_pose={k: float(v) for k, v in d["wrist_pose"].items()},
            wrist_pose_tolerance_deg=float(d["wrist_pose_tolerance_deg"]),
            ref_patches_top=_arr(d["ref_patches_top"]).reshape(-1, 3),
            ref_patches_wrist=_arr(d["ref_patches_wrist"]).reshape(-1, 3),
            reference_rig=d.get("reference_rig", ""), created=d.get("created", ""), extra=d.get("extra", {}),
        )

    def canonical_json(self) -> str:
        return json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"))

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:16]

    def save(self, directory: str | Path, ref_top: np.ndarray | None = None,
             ref_wrist: np.ndarray | None = None) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "profile.json").write_text(json.dumps(self.to_json(), indent=1, sort_keys=True) + "\n")
        if ref_top is not None:
            write_rgb(d / "reference_top.png", ref_top)
        if ref_wrist is not None:
            write_rgb(d / "reference_wrist.png", ref_wrist)
        return d

    @classmethod
    def load(cls, directory_or_id: str | Path) -> "Profile":
        p = Path(directory_or_id)
        if not (p / "profile.json").exists():
            p = PROFILES_DIR / str(directory_or_id)
        prof = cls.from_json(json.loads((p / "profile.json").read_text()))
        prof._dir = p  # not serialized: where the reference images live
        return prof

    @staticmethod
    def reference_images(directory: str | Path) -> tuple[np.ndarray | None, np.ndarray | None]:
        d = Path(directory)
        get = lambda n: read_rgb(d / n) if (d / n).exists() else None  # noqa: E731
        return get("reference_top.png"), get("reference_wrist.png")


def create(folder: CaptureFolder, params: dict[str, Any], arm: rm.ArmModel | None = None
           ) -> tuple[Profile, np.ndarray, np.ndarray]:
    """Create a profile from the reference rig's capture folder. Returns the profile and the canonical reference
    images (top, wrist)."""
    board = from_dict(BoardSpec, params.get("board"))
    card = from_dict(CardSpec, params.get("card"))
    steps = from_dict(StepSettings, params.get("steps"))
    joint_map = from_dict(rm.JointMap, params.get("joint_map"))
    if params.get("template"):
        template = from_dict(TemplateSpec, params["template"])
    else:
        fp, z = rm.base_footprint_mm()
        from .board import default_template

        template = default_template(board, fp, z)
    top_p, wrist_p = params.get("top", {}), params.get("wrist", {})
    top_size = tuple(top_p.get("size", (320, 240)))
    wrist_size = tuple(wrist_p.get("size", (320, 240)))

    # Overhead: the canonical view is the reference camera's undistorted image, cropped and resized.
    intr_top = measure.intrinsics(folder, "top", board, steps)
    sheet_top = folder.sheet("top")
    ids, px = measure.detect_sheet(sheet_top, "top", board, steps)
    und = geometry.undistort_px(px, intr_top)
    w, h = intr_top.size
    m = 0.06
    x0, y0, cw, ch = top_p.get("crop_px", (w * m, h * m, w * (1 - 2 * m), h * (1 - 2 * m)))
    S = np.array([[top_size[0] / cw, 0.0, -top_size[0] / cw * x0], [0.0, top_size[1] / ch, -top_size[1] / ch * y0],
                  [0.0, 0.0, 1.0]])
    ref_canon = (S @ np.c_[und, np.ones(len(und))].T).T[:, :2]
    from .board import corner_points_mm

    H_board_to_canon, _ = geometry.fit_homography(corner_points_mm(board)[ids], ref_canon)
    _, _, A = measure.base_board_transforms(template)
    H_base_to_canon = H_board_to_canon @ A

    # Wrist: canonical camera = the reference mount, with the agreed field of view and size.
    arm = arm or rm.ArmModel(*intr_top.size, joint_map=joint_map)
    intr_w = measure.intrinsics(folder, "wrist", board, steps)
    ids_w, px_w = measure.detect_sheet(folder.sheet("wrist"), "wrist", board, steps)
    pose_w = geometry.board_pose(ids_w, px_w, board, intr_w)
    wrist_pose = folder.meta["joints_wrist"]
    M_ref = measure.wrist_mount(pose_w, template, arm.body_rotation(joint_map.to_qpos(wrist_pose)))
    K_wrist = geometry.canonical_wrist_K(wrist_size, float(wrist_p.get("fov_diag_deg", 90.0)))

    mx, my, cov_top = geometry.top_map(S, intr_top, top_size)
    ref_top = _remap(sheet_top, mx, my)
    wx, wy, cov_w = geometry.wrist_map(np.eye(3), K_wrist, intr_w, wrist_size)
    if cov_w < 0.999:
        raise measure.CalibrationError(
            f"reference wrist lens covers only {cov_w:.1%} of a {wrist_p.get('fov_diag_deg', 90.0)} deg view; "
            f"lower wrist.fov_diag_deg")
    ref_wrist = _remap(folder.sheet("wrist"), wx, wy)

    pt, half_t = measure.patches_top(card, H_board_to_canon)
    pw, half_w = measure.patches_wrist(card, pose_w, np.eye(3), K_wrist)
    prof = Profile(
        name=str(params["name"]), version=int(params["version"]), board=board, card=card, template=template,
        steps=steps, joint_map=joint_map, region_mm=_arr(params.get("region_mm", [])).reshape(-1, 2),
        keep_mm=_arr(params.get("keep_mm", [])).reshape(-1, 2), top_size=top_size,
        H_base_to_canon=H_base_to_canon, H_board_to_canon=H_board_to_canon, ref_ids=ids, ref_canon_px=ref_canon,
        wrist_size=wrist_size, wrist_fov_deg=float(wrist_p.get("fov_diag_deg", 90.0)), K_wrist=K_wrist,
        M_ref=M_ref, wrist_pose={k: float(v) for k, v in wrist_pose.items()},
        wrist_pose_tolerance_deg=float(wrist_p.get("pose_tolerance_deg", 5.0)),
        ref_patches_top=colour.sample_patches(ref_top, pt, half_t),
        ref_patches_wrist=colour.sample_patches(ref_wrist, pw, half_w),
        reference_rig=str(folder.meta.get("rig", "")),
        created=_dt.date.today().isoformat(),
        extra={"top_coverage_of_reference": cov_top},
    )
    return prof, ref_top, ref_wrist


def _remap(img: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
