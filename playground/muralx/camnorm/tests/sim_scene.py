"""A simulated SO-101 rig: overhead and wrist cameras over a textured table, the arm rendered with MuJoCo.

Each rig has its own camera placement, lenses (with distortion), wrist mount angle, colour response and desk, so
calibrating one rig against another's profile exercises every step of camnorm with known ground truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from camnorm import board as board_mod
from camnorm import robot_model as rm
from camnorm.folder import write_meta, write_rgb
from camnorm.spec import BoardSpec, CardSpec

from . import synth

SIZE = (640, 480)
START_Q = np.array([0.0, -1.75, 1.6, -0.8, 0.0, 0.0])  # folded back over the base, clear of the sheet
WRIST_Q = np.array([0.0, 0.0, 0.0, 1.7, 0.0, 0.0])  # wrist camera looking down at the sheet and card
# Background poses (model radians): arm swept to the sides and folded so every table pixel is free in some of them.
BACKGROUND_Q = [
    START_Q,  # folded back: frees the table right in front of the base
    np.array([1.3, -1.2, 1.0, 1.0, 0.0, 0.0]),
    np.array([-1.3, -1.2, 1.0, 1.0, 0.0, 0.0]),
    np.array([0.0, -1.7, 1.6, 0.9, 0.0, 0.0]),
    np.array([1.9, -0.8, 0.5, 1.2, 0.0, 0.0]),
    np.array([-1.9, -0.8, 0.5, 1.2, 0.0, 0.0]),
]


@dataclass
class SimRig:
    name: str
    top_pos_mm: tuple = (520.0, 0.0, 600.0)
    top_target_mm: tuple = (160.0, 0.0, 0.0)
    top_roll_deg: float = 0.0
    top_f: float = 520.0
    top_D: tuple = (-0.06, 0.02, 0.0, 0.0, 0.0)
    wrist_f: float = 330.0
    wrist_D: tuple = (-0.18, 0.04, 0.0, 0.0, 0.0)
    mount_pos_m: tuple = (0.0, 0.045, -0.035)  # wrist camera position in the gripper frame
    mount_rot_deg: tuple = (0.0, 0.0, 0.0)  # extra mount rotation (rig-to-rig variation)
    colour: np.ndarray = field(default_factory=lambda: np.hstack([np.eye(3), np.zeros((3, 1))]))
    desk_seed: int = 0
    clutter: list = field(default_factory=list)

    board: BoardSpec = field(default_factory=BoardSpec)
    card: CardSpec = field(default_factory=CardSpec)

    def __post_init__(self) -> None:
        self.footprint, self.table_z = rm.base_footprint_mm()
        self.template = board_mod.default_template(self.board, self.footprint, self.table_z)
        self.tex = synth.table_texture(self.board, self.card, self.template, self.footprint, self.desk_seed,
                                       self.clutter)
        self.tex_clear = synth.table_texture(self.board, self.card, self.template, self.footprint, self.desk_seed,
                                             self.clutter, with_sheet=False)  # the table once the sheet is removed
        self.K_top = synth.K_from(self.top_f)
        self.R_top, self.t_top = synth.look_at(self.top_pos_mm, self.top_target_mm, self.top_roll_deg)
        self.K_wrist = synth.K_from(self.wrist_f)
        # Wrist camera axes (OpenCV) in the gripper frame: looks along the gripper's -z (towards the jaw tips).
        self.M = np.diag([1.0, -1.0, -1.0]) @ synth.rot(*self.mount_rot_deg)
        self.arm = rm.ArmModel(*SIZE)

    # ---- cameras -------------------------------------------------------------------------------------------
    def wrist_extrinsics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.arm.set_qpos(q)
        bid = self.arm.model.body("gripper").id
        G = self.arm.data.xmat[bid].reshape(3, 3)
        g = self.arm.data.xpos[bid] * 1000.0
        R_base_cam = G @ self.M
        c = g + G @ (np.asarray(self.mount_pos_m) * 1000.0)
        R_cb = R_base_cam.T
        return R_cb, -R_cb @ c

    def _view(self, q, K, D, R, t, tex=None, robot=True) -> np.ndarray:
        img = synth.plane_view(self.tex if tex is None else tex, synth.tex_to_base(), K, R, t, SIZE,
                               z0=self.table_z)
        if robot and q is not None:
            rgb, mask = self.arm.render(q, K, R, t)
            img = np.where(mask[..., None] > 0, rgb, img)
        img = synth.distort(img, K, np.asarray(D))
        return colour_apply(img, self.colour)

    def top(self, q, robot=True, tex=None) -> np.ndarray:
        return self._view(q, self.K_top, self.top_D, self.R_top, self.t_top, tex, robot)

    def wrist(self, q) -> np.ndarray:
        R, t = self.wrist_extrinsics(q)
        return self._view(q, self.K_wrist, self.wrist_D, R, t)

    def intrinsics_views(self, camera: str, n: int = 20, seed: int = 1) -> list[np.ndarray]:
        """The sheet held at varied angles in front of the camera (for lens calibration)."""
        K, D = (self.K_top, self.top_D) if camera == "top" else (self.K_wrist, self.wrist_D)
        tex, T = synth.board_texture(self.board)
        w_mm, h_mm = self.board.size_mm
        rng = np.random.default_rng(seed)
        out = []
        for i in range(n):
            dist = rng.uniform(300, 450) if camera == "top" else rng.uniform(200, 320)
            R = synth.rot(rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-20, 20))
            centre = np.array([w_mm / 2, h_mm / 2, 0.0])
            spread = dist / 3.0  # corners should reach every part of the image
            off = np.array([rng.uniform(-spread, spread), rng.uniform(-0.7 * spread, 0.7 * spread), dist])
            t = off - R @ centre
            img = synth.plane_view(tex, T, K, R, t, SIZE, background=(90, 90, 90))
            out.append(synth.distort(img, K, np.asarray(D)))
        return out

    # ---- capture folder ------------------------------------------------------------------------------------
    def write_capture(self, root: Path, wrist_q: np.ndarray, poses=BACKGROUND_Q, known_intrinsics: bool = False,
                      joint_map: rm.JointMap | None = None) -> Path:
        jm = joint_map or rm.JointMap()
        root = Path(root)
        write_rgb(root / "sheet_top.png", self.top(START_Q))
        write_rgb(root / "sheet_wrist.png", self.wrist(wrist_q))
        for i, q in enumerate(poses):
            write_rgb(root / "poses" / f"{i}_top.png", self.top(q, tex=self.tex_clear))  # sheet removed by now
        (root / "poses" / "joints.json").write_text(json.dumps([jm.from_qpos(q) for q in poses]))
        meta = {"rig": self.name, "size": list(SIZE), "devices": {"top": "sim:top", "wrist": "sim:wrist"},
                "joints_start": jm.from_qpos(START_Q), "joints_wrist": jm.from_qpos(wrist_q),
                "controls": {"top": {}, "wrist": {}}, "unlocked": {"top": [], "wrist": []}}
        if known_intrinsics:
            meta["intrinsics"] = {"top": {"K": self.K_top.tolist(), "D": list(self.top_D)},
                                  "wrist": {"K": self.K_wrist.tolist(), "D": list(self.wrist_D)}}
        else:
            for cam in ("top", "wrist"):
                for i, img in enumerate(self.intrinsics_views(cam)):
                    write_rgb(root / f"intrinsics_{cam}" / f"{i:02d}.png", img)
        write_meta(root, meta)
        return root


def colour_apply(img: np.ndarray, M: np.ndarray) -> np.ndarray:
    return np.clip(np.round(cv2.transform(img.astype(np.float32), np.asarray(M, np.float32))), 0, 255).astype(np.uint8)
