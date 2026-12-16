"""Plain settings types shared by every camnorm module, and their (de)serialization.

All lengths are millimetres and all positions on the table are in the robot **base frame**: x forward (the way the
arm reaches), y to the robot's left, z up, origin at the base's mounting origin as in the SO-101 MJCF.
"""

from __future__ import annotations

import dataclasses
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BoardSpec:
    """A ChArUco board: a checkerboard whose white squares carry ArUco markers, so partial views still give ids."""

    squares_x: int = 7  # columns of squares
    squares_y: int = 5  # rows of squares
    square_mm: float = 32.0  # large enough for a 640x480 overhead camera ~60 cm away
    marker_mm: float = 24.0
    dictionary: str = "DICT_4X4_50"  # coarse bits: easier to read at low resolution

    @property
    def size_mm(self) -> tuple[float, float]:
        return self.squares_x * self.square_mm, self.squares_y * self.square_mm


@dataclass(frozen=True)
class CardSpec:
    """A commercial colour card placed in a printed outline next to the board.

    Positions are in the board frame (mm): x along the board's columns, y along its rows, origin at the board's
    corner 0. The defaults describe a 4 x 6 patch card; measure your actual card and set these in the profile.
    """

    origin_mm: tuple[float, float] = (58.0, 170.0)  # card's top-left corner in the board frame
    width_mm: float = 108.0
    height_mm: float = 72.0
    rows: int = 4
    cols: int = 6
    first_patch_mm: tuple[float, float] = (9.0, 9.0)  # centre of patch (row 0, col 0) from the card's corner
    pitch_mm: float = 18.0  # centre-to-centre distance between neighbouring patches
    sample_mm: float = 8.0  # side of the square sampled at each patch centre

    def patch_centres_board_mm(self) -> list[tuple[float, float]]:
        """Patch centres in the board frame, row-major."""
        ox, oy = self.origin_mm
        fx, fy = self.first_patch_mm
        return [
            (ox + fx + c * self.pitch_mm, oy + fy + r * self.pitch_mm)
            for r in range(self.rows)
            for c in range(self.cols)
        ]


@dataclass(frozen=True)
class TemplateSpec:
    """Where the printed sheet puts the board relative to the robot base.

    The board lies face up on the table in front of the base. Its x axis (columns) points to the robot's left
    (base +y) and its y axis (rows) points forward (base +x); OpenCV's board z then points down into the table.
    ``board_origin_mm`` is the position of board corner 0 in the base frame.
    """

    gap_mm: float = 10.0  # clearance between the base's front edge and the board
    board_origin_mm: tuple[float, float, float] | None = None  # filled in from the base footprint when None
    paper_mm: tuple[float, float] = (420.0, 297.0)  # A3 landscape


@dataclass(frozen=True)
class StepSettings:
    """Which pipeline steps run, and their parameters. Part of the profile."""

    geometry: bool = True
    colour: bool = True
    colour_linear: bool = False  # fit the colour matrix on linearized (gamma-decoded) values
    region_mask: bool = True
    background_mask: bool = True
    camera_lock: bool = True
    grey: int = 128  # value painted over masked pixels
    background_threshold: float = 24.0  # max channel difference (0-255) still counted as background
    background_open_px: int = 3  # morphological opening of the foreground before dilation
    background_dilate_px: int = 7
    arm_mask_dilate_px: int = 15  # widening of rendered arm silhouettes (rig spread, shadows)
    min_arm_free_poses: int = 2
    max_reprojection_px: float = 1.0
    max_colour_error: float = 12.0  # mean absolute patch error (0-255) after correction
    min_corners: int = 12


def to_dict(obj: Any) -> Any:
    """Dataclasses (nested) to plain JSON types."""
    if dataclasses.is_dataclass(obj):
        return {f.name: to_dict(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [to_dict(v) for v in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj


def from_dict[T](cls: type[T], data: dict[str, Any] | None) -> T:
    """Build a flat settings dataclass from a dict; lists become tuples; unknown keys are an error."""
    data = dict(data or {})
    names = {f.name for f in dataclasses.fields(cls)}  # type: ignore[arg-type]
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in data.items()})  # type: ignore[call-arg]


def read_toml(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def write_json(path: str | Path, data: Any) -> None:
    Path(path).write_text(json.dumps(to_dict(data), indent=2, sort_keys=True) + "\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


@dataclass
class Polygons:
    """Table-plane polygons (base frame, mm) defining what the overhead view keeps."""

    region: list[tuple[float, float]] = field(default_factory=list)  # outside: painted grey
    keep: list[tuple[float, float]] = field(default_factory=list)  # never greyed by the background mask
