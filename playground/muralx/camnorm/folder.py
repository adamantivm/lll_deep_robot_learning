"""Capture folders: the frames and readings a calibration is computed from.

The same layout is written by the live capture tool (``capture.py``), by the simulation tests, or by hand::

    meta.json                  rig, devices, size, joint readings, camera controls, optional known intrinsics
    intrinsics_top/*.png       sheet held at varied angles (skipped when meta.json gives intrinsics)
    intrinsics_wrist/*.png
    sheet_top.png              arm in its start pose, sheet + colour card in the template
    sheet_wrist.png            arm in the wrist calibration pose
    poses/<i>_top.png          background poses (task objects removed)
    poses/joints.json          list of joint readings, one per pose, LeRobot keys ("shoulder_pan.pos", degrees)

Images are stored as ordinary PNGs (RGB on disk); this module returns RGB uint8 arrays.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_rgb(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR)):
        raise OSError(f"could not write {path}")


@dataclass
class CaptureFolder:
    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.meta: dict[str, Any] = json.loads((self.root / "meta.json").read_text())

    def intrinsics_images(self, camera: str) -> list[np.ndarray]:
        return [read_rgb(p) for p in sorted((self.root / f"intrinsics_{camera}").glob("*.png"))]

    def sheet(self, camera: str) -> np.ndarray:
        return read_rgb(self.root / f"sheet_{camera}.png")

    def poses(self) -> tuple[list[np.ndarray], list[dict[str, float]]]:
        joints = json.loads((self.root / "poses" / "joints.json").read_text())
        frames = [read_rgb(self.root / "poses" / f"{i}_top.png") for i in range(len(joints))]
        return frames, joints


def write_meta(root: str | Path, meta: dict[str, Any]) -> None:
    Path(root).mkdir(parents=True, exist_ok=True)
    (Path(root) / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
