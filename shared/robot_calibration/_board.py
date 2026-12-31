"""The calibration target: two printed pages, each with a ChArUco pattern (a chessboard with an
ArUco marker in every white square), lying in landscape in front of the robot. One geometry
description feeds the PDFs, the test renderer and the detector.

    page 1, FAR  : the larger pattern. Left whole.
    page 2, NEAR : a smaller pattern. Cut along two printed lines: its far edge is laid on page 1
                   (half marks on both pages meet to make X's), its near edge is pushed against the
                   robot's base, with a tab that slides under the base to centre it.

Both patterns are in one frame, the board frame, in metres: origin at the outer corner of the FAR
pattern that is top-left on the printed page, x to the right, y down the page (towards the robot),
z into the table. The frame belongs to the NEAR page, the one the robot's base holds in place: where
the FAR page lies in it when the half marks meet exactly is the nominal layout, and `page_offset`
says how far the FAR page really is from that (the solver measures it from the pictures).
Chessboard corners and markers are numbered through both pages, FAR first.

The pattern is the same on US-letter and A4 paper: everything is drawn in a box that both hold,
centred on the page, and nothing is measured from a paper edge.

Version 1 of the target was a single portrait page; its geometry is kept so that sessions recorded
with it can still be solved. It can no longer be printed.

Pixel coordinates everywhere are pixel centres: the centre of the top-left pixel is (0, 0), as in
cv2.projectPoints and cv2.cornerSubPix.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

# Landscape: width, height.
PAPERS_MM = {"letter": (279.4, 215.9), "a4": (297.0, 210.0)}
CONTENT_MM = (279.4, 210.0)  # the box that every paper holds; it is drawn centred on the page
# Inside that box, down the page. The bottom of a page is where printers leave most unprinted
# (up to 13 mm), so the small margins are at the top.
FAR_TOP_MM = 11.0  # FAR page: from the top of the box to the pattern
JOINT_MM = 10.0  # from a pattern to the joint line, on either page
NEAR_TOP_MM = 16.0  # NEAR page: from the top of the box to the joint line (cut away above it)
ROBOT_MARGIN_MM = 15.0  # NEAR page: from the pattern to the edge that meets the robot
MARK_MM = 7.5  # half the size of an alignment mark: each page holds one half of every X
MARKS_AT_MM = (-105.0, 0.0, 105.0)  # the marks, along the joint line, from the centre line
MARKER_CELLS = 6  # a 4x4 marker plus its one-cell black border
DEFAULT_SPEC_NAME = "charuco_7x5_35mm"  # the tracked target in fiducial/
# CharucoDetector reports chessboard corners half a pixel right and down of the pixel-centre
# convention; its marker corners are already pixel centres (measured; pinned by tests/test_board.py).
_CHESSBOARD_OFFSET_PX = 0.5
# Version 1: the paper edge was the ROBOT SIDE edge, this far from the pattern, and a spacer left
# 50 mm between it and the front of the base plate.
_V1_ROBOT_MARGIN_MM = 22.4
_V1_GAP_MM = 50.26


# ---- the robot's base, as far as placing the sheet goes
#
# From base_so101_v2.stl of the MuJoCo Menagerie SO101 (Apache-2.0), in the base frame of
# so101_calib.xml, millimetres: x forward, y left. The base plate does NOT lie on the table: it
# stands 2.4 mm above it on runners 3 mm wide, so a sheet of paper slides under the plate and
# stops at the runners. Runners: (y of the centre line, x of the rear end, x of the front end,
# width), the left half; the right half mirrors it. Their ends are rounded.
BASE_RUNNERS_MM = (
    (15.875, -20.0, 50.8, 3.0),
    (23.81, 55.5, 64.34, 3.0),
    (31.75, -16.4, 64.34, 3.0),
    (39.69, -20.0, 50.8, 3.0),
    (47.62, 0.7, 37.0, 3.0),
    (54.76, 13.7, 24.7, 1.4),
)
RUNNER_FRONT_MM = 64.34  # where the four foremost runners end: what a sheet's edge runs into
PLATE_FRONT_MM = 64.6  # the front of the base as seen from above (the planner's BASE_FRONT_X)
# The plate as seen from above, left half (y >= 0), from the rear to the notch between the feet.
BASE_OUTLINE_MM = (
    (-22.4, 0.0),
    (-22.4, 41.3),
    (-20.4, 43.3),
    (-6.3, 43.3),
    (14.5, 55.4),
    (23.9, 55.4),
    (25.2, 54.9),
    (63.7, 32.6),
    (64.6, 30.8),
    (64.6, 24.8),
    (63.4, 22.7),
    (42.2, 10.6),
    (21.4, 10.5),
    (19.4, 9.2),
    (13.9, 9.2),
    (7.6, 13.9),
    (5.0, 14.2),
    (2.7, 12.5),
    (2.0, 10.6),
    (2.0, 0.0),
)

# The NEAR page's edge is pushed against the ends of the four foremost runners; its tab, between
# the two innermost runners, centres it.
TAB_HALF_WIDTH_MM = 14.0  # the innermost runners' inner faces are 14.375 mm off the centre line
TAB_LENGTH_MM = 45.0  # reaches 31 mm in between the innermost runners
TAB_TAPER_MM = (8.0, 4.0)  # the tab's end narrows over this length, by this much on each side


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 7
    squares_y: int = 5  # rows of the FAR page
    square_mm: float = 35.0
    marker_mm: float = 26.0
    dictionary: str = "DICT_4X4_50"
    version: int = 2
    # What the printed FAR pattern measures between the outer edges of its squares. None means
    # nominal. Both pages come out of the same printer: the scale is taken to hold for both.
    measured_width_mm: float | None = None
    measured_height_mm: float | None = None
    near_squares_y: int = 3  # rows of the NEAR page; 0 for the one-page target of version 1

    @property
    def width_mm(self) -> float:
        return self.squares_x * self.square_mm

    @property
    def height_mm(self) -> float:
        """Of the FAR pattern."""
        return self.squares_y * self.square_mm

    @property
    def scale(self) -> np.ndarray:
        """Printed size over nominal size, for x and y."""
        return np.array(
            [
                (self.measured_width_mm or self.width_mm) / self.width_mm,
                (self.measured_height_mm or self.height_mm) / self.height_mm,
            ]
        )

    @property
    def name(self) -> str:
        return f"charuco_{self.squares_x}x{self.squares_y}_{self.square_mm:g}mm"

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> BoardSpec:
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        known.setdefault("near_squares_y", 0)  # descriptions from before there was a NEAR page
        return cls(**known)


def move_points(points: np.ndarray, pivot: np.ndarray, offset) -> np.ndarray:
    """Points (..., 3) of a flat sheet after the sheet is turned by offset[2] radians about the
    pivot (x, y) and then shifted by offset[:2], all in the sheet's plane."""
    dx, dy, angle = offset
    c, s = np.cos(angle), np.sin(angle)
    out = np.array(points, float)
    x, y = out[..., 0] - pivot[0], out[..., 1] - pivot[1]
    out[..., 0] = pivot[0] + c * x - s * y + dx
    out[..., 1] = pivot[1] + s * x + c * y + dy
    return out


def compose_offsets(first, then) -> np.ndarray:
    """The one (dx, dy, angle) that moves a sheet as `first` and then `then` do, about one pivot."""
    x, y, turned = first
    dx, dy, angle = then
    c, s = np.cos(angle), np.sin(angle)
    return np.array([c * x - s * y + dx, s * x + c * y + dy, turned + angle])


class Board:
    """Geometry of a BoardSpec: where the corners, markers and black areas are.

    page_offset: (dx, dy, angle), metres and radians, of the FAR page from where the alignment
    marks put it, turned about the middle of the joint line (see move_points)."""

    def __init__(self, spec: BoardSpec | None = None, page_offset=(0.0, 0.0, 0.0)):
        self.spec = spec or BoardSpec()
        s = self.spec
        self.page_offset = np.array(page_offset, float)
        self.cv_dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, s.dictionary))
        # Nominal size in metres. Detection does not depend on the metric size; the measured print
        # scale is applied to the points handed to the solver (corner_points, marker_points).
        size = (s.square_mm * 1e-3, s.marker_mm * 1e-3, self.cv_dictionary)
        self.cv_board = cv2.aruco.CharucoBoard((s.squares_x, s.squares_y), *size)  # the FAR page
        self.cv_boards = [self.cv_board]
        if s.near_squares_y:
            # The NEAR page carries the marker ids that follow the FAR page's.
            shape = (s.squares_x, s.near_squares_y)
            first = len(self.cv_board.getIds())
            count = len(cv2.aruco.CharucoBoard(shape, *size).getIds())
            if first + count > len(self.cv_dictionary.bytesList):
                raise ValueError(f"{s.dictionary} has too few markers for both pages")
            ids = np.arange(first, first + count)
            self.cv_boards.append(cv2.aruco.CharucoBoard(shape, *size, ids))
        elif self.page_offset.any():
            raise ValueError("a one-page target has no page offset")

    # -- the layout, nominal millimetres in the board frame

    @property
    def two_pages(self) -> bool:
        return len(self.cv_boards) == 2

    @cached_property
    def joint_mm(self) -> float:
        """y of the line on which the two pages meet (a one-page target has none)."""
        return self.spec.height_mm + JOINT_MM

    @cached_property
    def page_origins_mm(self) -> list[tuple[float, float]]:
        """Where each page's pattern begins (its top-left outer corner)."""
        return [(0.0, 0.0), (0.0, self.joint_mm + JOINT_MM)][: len(self.cv_boards)]

    @cached_property
    def robot_edge_mm(self) -> float:
        """y of the target's edge towards the robot: what its place in front of the base is told by."""
        s = self.spec
        if not self.two_pages:
            return s.height_mm + _V1_ROBOT_MARGIN_MM
        return self.page_origins_mm[1][1] + s.near_squares_y * s.square_mm + ROBOT_MARGIN_MM

    @property
    def default_gap_mm(self) -> float:
        """From the ends of the base's front runners to the robot edge, as the target is meant to
        lie: the NEAR page touches them."""
        return 0.0 if self.two_pages else _V1_GAP_MM

    @cached_property
    def size_mm(self) -> tuple[float, float]:
        """Width and height of the rectangle around all patterns, from the board frame's origin."""
        s = self.spec
        if not self.two_pages:
            return s.width_mm, s.height_mm
        return s.width_mm, self.page_origins_mm[1][1] + s.near_squares_y * s.square_mm

    # -- points for the detector and the solver

    @cached_property
    def scale3(self) -> np.ndarray:
        return np.array([*self.spec.scale, 1.0])

    @cached_property
    def pivot(self) -> np.ndarray:
        """(2,) the middle of the joint line, metres: what page_offset turns the FAR page about."""
        return np.array([self.spec.width_mm / 2, self.joint_mm]) * 1e-3 * self.spec.scale

    def _placed(self, per_page: list[np.ndarray]) -> np.ndarray:
        """Nominal metres of each page's own pattern -> the board frame as printed and as laid."""
        placed = []
        for index, (points, origin) in enumerate(zip(per_page, self.page_origins_mm)):
            points = (points + [origin[0] * 1e-3, origin[1] * 1e-3, 0.0]) * self.scale3
            placed.append(
                move_points(points, self.pivot, self.page_offset) if index == 0 else points
            )
        return np.concatenate(placed)

    @cached_property
    def corner_points(self) -> np.ndarray:
        """(N, 3) inner chessboard corners in the board frame, metres. Row index = corner id."""
        return self._placed(
            [np.asarray(b.getChessboardCorners(), float).reshape(-1, 3) for b in self.cv_boards]
        )

    @cached_property
    def corner_far(self) -> np.ndarray:
        """(N,) whether a chessboard corner is on the FAR page."""
        return np.arange(len(self.corner_points)) < len(self.cv_board.getChessboardCorners())

    @cached_property
    def marker_ids(self) -> np.ndarray:
        """(M,) ascending: the FAR page's, then the NEAR page's."""
        return np.concatenate([np.asarray(b.getIds()).reshape(-1) for b in self.cv_boards])

    @cached_property
    def marker_points(self) -> np.ndarray:
        """(M, 4, 3) marker corners (top-left, top-right, bottom-right, bottom-left), metres."""
        return self._placed(
            [
                np.array([np.asarray(p, float).reshape(4, 3) for p in b.getObjPoints()])
                for b in self.cv_boards
            ]
        )

    @cached_property
    def marker_far(self) -> np.ndarray:
        """(M,) whether a marker is on the FAR page."""
        return np.arange(len(self.marker_ids)) < len(self.cv_board.getIds())

    @cached_property
    def corner_markers(self) -> list[np.ndarray]:
        """For each chessboard corner, the rows of marker_points of the markers that touch it.

        The detector only reports a corner when these markers are detected, so a corner near the
        image border is often missing although the corner itself is in view.
        """
        centres = self.marker_points.mean(axis=1)
        reach = 0.75 * self.spec.square_mm * 1e-3 * self.spec.scale.max()
        return [
            np.flatnonzero(np.linalg.norm(centres - c, axis=1) < reach) for c in self.corner_points
        ]

    def moved(self, step) -> Board:
        """This target with its FAR page moved by a further (dx, dy, angle)."""
        return Board(self.spec, compose_offsets(self.page_offset, step))

    def page_rects_mm(self, page: int) -> np.ndarray:
        """(K, 4) x, y, width, height of every black area of one page (0 = FAR), nominal mm in the
        board frame with the pages laid exactly."""
        s = self.spec
        cv_board, (ox, oy) = self.cv_boards[page], self.page_origins_mm[page]
        nx, ny = cv_board.getChessboardSize()
        # Which squares are black is read from OpenCV's own drawing, so that the sheet can never
        # disagree with the detector about the pattern. The probe point sits in the white rim that
        # surrounds a marker, so a marker square reads white whatever its bits are.
        px = 40
        image = cv_board.generateImage((nx * px, ny * px))
        probe = max(1, int(px * (s.square_mm - s.marker_mm) / s.square_mm / 4))
        rects = [
            (ox + i * s.square_mm, oy + j * s.square_mm, s.square_mm, s.square_mm)
            for j in range(ny)
            for i in range(nx)
            if image[j * px + probe, i * px + probe] < 128
        ]
        cell = s.marker_mm / MARKER_CELLS
        nominal = np.array([np.asarray(p).reshape(4, 3) for p in cv_board.getObjPoints()])
        for marker_id, corners in zip(np.asarray(cv_board.getIds()).reshape(-1), nominal * 1e3):
            bits = self.cv_dictionary.generateImageMarker(int(marker_id), MARKER_CELLS)
            x0, y0 = corners[0, :2] + [ox, oy]
            rects += [
                (x0 + c * cell, y0 + r * cell, cell, cell)
                for r in range(MARKER_CELLS)
                for c in range(MARKER_CELLS)
                if bits[r, c] < 128
            ]
        return np.array(rects)

    @cached_property
    def black_rects_mm(self) -> np.ndarray:
        """(K, 4) every black area of the whole target, as page_rects_mm."""
        return np.concatenate([self.page_rects_mm(page) for page in range(len(self.cv_boards))])


@dataclass
class Detection:
    ids: np.ndarray  # (n,) chessboard corner ids
    corners: np.ndarray  # (n, 2) pixels
    marker_ids: np.ndarray  # (m,)
    marker_corners: np.ndarray  # (m, 4, 2) pixels

    def __len__(self) -> int:
        return len(self.ids)


class Detector:
    def __init__(self, board: Board):
        self.board = board
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detectors = [
            cv2.aruco.CharucoDetector(cv_board, cv2.aruco.CharucoParameters(), params)
            for cv_board in board.cv_boards
        ]

    def detect(self, image: np.ndarray) -> Detection:
        """Find the target in a grey or BGR image: whatever is in view of either page. Returns an
        empty Detection when nothing is."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        found, first_corner = [], 0
        for detector, cv_board in zip(self._detectors, self.board.cv_boards):
            corners, ids, marker_corners, marker_ids = detector.detectBoard(gray)
            if ids is None or len(ids) == 0:
                ids, corners = np.zeros(0, int), np.zeros((0, 2))
            else:
                ids = np.asarray(ids).reshape(-1) + first_corner
                corners = np.asarray(corners, float).reshape(-1, 2) - _CHESSBOARD_OFFSET_PX
            if marker_ids is None or len(marker_ids) == 0:
                marker_ids, marker_corners = np.zeros(0, int), np.zeros((0, 4, 2))
            else:
                # Every marker in the picture is reported, the other page's too: keep this page's.
                marker_ids = np.asarray(marker_ids).reshape(-1)
                marker_corners = np.asarray(marker_corners, float).reshape(-1, 4, 2)
                own = np.isin(marker_ids, np.asarray(cv_board.getIds()).reshape(-1))
                order = np.argsort(marker_ids[own])
                marker_ids, marker_corners = marker_ids[own][order], marker_corners[own][order]
            found.append((ids, corners, marker_ids, marker_corners))
            first_corner += len(cv_board.getChessboardCorners())
        return Detection(*(np.concatenate(part) for part in zip(*found)))


def predict_detection(
    board: Board,
    intrinsics,
    T_camera_board: np.ndarray,
    margin_px: float = 8.0,
    max_view_angle_deg: float = 65.0,
) -> Detection:
    """What the detector should report for a camera at this pose, with exact pixel positions.

    A marker counts when all four of its corners are inside the image (less a margin) and it is not
    seen at a grazing angle; a chessboard corner counts when it is inside the image and both markers
    touching it count, which is the detector's own rule. `intrinsics` is a CameraIntrinsics.
    """
    R, t = T_camera_board[:3, :3], T_camera_board[:3, 3]
    width, height = intrinsics.size
    # A distortion polynomial is only good as far out as the pictures it was fitted to reach. Further
    # out it turns back and puts points that are far out of view into the picture: nothing counts
    # beyond the angle at which a point stops moving outwards.
    slopes = np.linspace(0.0, 4.0, 401)
    along = intrinsics.project(
        np.column_stack([slopes, np.zeros_like(slopes), np.ones_like(slopes)])
    )
    turns = np.flatnonzero(np.diff(along[:, 0]) <= 0)
    max_slope = slopes[turns[0]] if len(turns) else np.inf

    def project(points):
        in_camera = points @ R.T + t
        depth = in_camera[..., 2]
        pixels = intrinsics.project(np.where(depth[..., None] > 1e-3, in_camera, [0.0, 0.0, 1.0]))
        off_axis = np.linalg.norm(in_camera[..., :2], axis=-1) / np.maximum(depth, 1e-3)
        inside = (
            (depth > 0.03)
            & (off_axis < max_slope)
            & (pixels[..., 0] > margin_px)
            & (pixels[..., 0] < width - 1 - margin_px)
            & (pixels[..., 1] > margin_px)
            & (pixels[..., 1] < height - 1 - margin_px)
        )
        return pixels, inside, in_camera

    marker_pixels, marker_inside, marker_in_camera = project(board.marker_points)
    # The board's printed side faces -z of the board frame: the camera must be on that side, and
    # must not look along the sheet.
    centres = marker_in_camera.mean(axis=1)
    rays = centres / np.linalg.norm(centres, axis=1, keepdims=True)
    facing = rays @ R[:, 2]  # cosine between the viewing ray and the board's z axis
    markers_ok = marker_inside.all(axis=1) & (facing > np.cos(np.radians(max_view_angle_deg)))
    corner_pixels, corner_inside, _ = project(board.corner_points)
    corners_ok = np.array(
        [
            inside and markers_ok[rows].all()
            for inside, rows in zip(corner_inside, board.corner_markers)
        ]
    )
    return Detection(
        np.flatnonzero(corners_ok),
        corner_pixels[corners_ok],
        board.marker_ids[markers_ok],
        marker_pixels[markers_ok],
    )


def render(board: Board, px_per_mm: float = 4.0, margin_mm: float = 12.0) -> np.ndarray:
    """Grey image of the patterns alone on white, the pages laid exactly, anti-aliased, for tests
    and previews.

    Board point (x, y) mm lands at pixel ((x + margin_mm) * px_per_mm - 0.5, same for y).
    """
    oversample = max(1, round(24 / px_per_mm))
    fine = px_per_mm * oversample
    width, height = board.size_mm
    size = lambda mm: round((mm + 2 * margin_mm) * px_per_mm) * oversample
    canvas = np.full((size(height), size(width)), 255, np.uint8)
    for x, y, w, h in board.black_rects_mm:
        c0, r0 = round((x + margin_mm) * fine), round((y + margin_mm) * fine)
        c1, r1 = round((x + w + margin_mm) * fine), round((y + h + margin_mm) * fine)
        canvas[r0:r1, c0:c1] = 0
    out = (canvas.shape[1] // oversample, canvas.shape[0] // oversample)
    return cv2.resize(canvas, out, interpolation=cv2.INTER_AREA)


# ---- the printed pages

PAGES = ("far", "near")


def page_origin_mm(board: Board, page: str, paper: str) -> tuple[float, float]:
    """Where the board frame's origin lands on a printed page, in that page's millimetres from
    its top-left corner (x right, y down). On the NEAR page that is a point above the paper."""
    paper_w, paper_h = PAPERS_MM[paper]
    x = (paper_w - board.spec.width_mm) / 2
    top = (paper_h - CONTENT_MM[1]) / 2
    if page == "far":
        return x, top + FAR_TOP_MM
    return x, top + NEAR_TOP_MM - board.joint_mm


def tab_cut_mm(board: Board) -> np.ndarray:
    """(n, 2) the NEAR page's edge towards the robot: straight, with the tab in the middle. Board
    frame, nominal mm, from far left to far right of any paper."""
    centre, edge = board.spec.width_mm / 2, board.robot_edge_mm
    half, (taper, narrow) = TAB_HALF_WIDTH_MM, TAB_TAPER_MM
    down = [
        (-half, edge),
        (-half, edge + TAB_LENGTH_MM - taper),
        (-half + narrow, edge + TAB_LENGTH_MM),
    ]
    up = [(-x, y) for x, y in reversed(down)]
    reach = max(w for w, _h in PAPERS_MM.values())
    return np.array(
        [(centre - reach, edge), *[(centre + x, y) for x, y in down + up], (centre + reach, edge)]
    )


def mark_strokes_mm(board: Board, page: str) -> list[np.ndarray]:
    """The alignment marks of one page, each a (3, 2) polyline, board frame, nominal mm: half an
    X, its point on the joint line. FAR page: the upper halves (V); NEAR page: the lower (Λ)."""
    centre, joint = board.spec.width_mm / 2, board.joint_mm
    away = -MARK_MM if page == "far" else MARK_MM
    return [
        np.array(
            [
                (centre + at - MARK_MM, joint + away),
                (centre + at, joint),
                (centre + at + MARK_MM, joint + away),
            ]
        )
        for at in MARKS_AT_MM
    ]


def check_fits(board: Board) -> None:
    """Raise ValueError when the target does not fit the box that every paper holds."""
    s = board.spec
    if not board.two_pages:
        raise ValueError("only the two-page target can be printed")
    unprinted = 12.0  # what a printer may leave blank along an edge
    far = FAR_TOP_MM + s.height_mm + JOINT_MM
    near = NEAR_TOP_MM + (board.robot_edge_mm - board.joint_mm) + TAB_LENGTH_MM
    if (
        s.width_mm + 2 * unprinted > CONTENT_MM[0]
        or far + unprinted > CONTENT_MM[1]
        or near + unprinted > CONTENT_MM[1]
    ):
        raise ValueError(
            f"a pattern {s.width_mm:g} mm wide with {s.squares_y} + {s.near_squares_y} rows "
            f"does not fit on landscape pages of {CONTENT_MM[0]:g} x {CONTENT_MM[1]:g} mm"
        )


def page_figure(board: Board, page: str = "far", paper: str = "letter"):
    """One printable page as a matplotlib Figure, in page millimetres with y down."""
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch, PathPatch, Polygon, Rectangle
    from matplotlib.path import Path as MplPath

    check_fits(board)
    s = board.spec
    page_w, page_h = PAPERS_MM[paper]
    ox, oy = page_origin_mm(board, page, paper)
    fig = Figure(figsize=(page_w / 25.4, page_h / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, page_w)
    ax.set_ylim(page_h, 0)
    ax.axis("off")
    points_per_mm = 72 / 25.4
    centre_x = ox + s.width_mm / 2
    joint = oy + board.joint_mm
    title = f"SO-101 calibration target v{s.version}"

    def line(xs, ys, width_mm=0.2, color="black", **kwargs):
        kwargs = {"solid_capstyle": "butt", "solid_joinstyle": "miter", **kwargs}
        ax.plot(xs, ys, color=color, lw=width_mm * points_per_mm, **kwargs)

    def text(x, y, string, size=6.5, **kwargs):
        kwargs = {"ha": "center", "va": "center", "color": "black", **kwargs}
        ax.text(x, y, string, fontsize=size, **kwargs)

    def pattern(index):
        # Every black area in ONE path: abutting rectangles then share their edges exactly and no
        # hairline can appear between them, as it could with separate patches.
        vertices, codes = [], []
        for x, y, w, h in board.page_rects_mm(index):
            x, y = x + ox, y + oy
            vertices += [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
            codes += [MplPath.MOVETO] + [MplPath.LINETO] * 3 + [MplPath.CLOSEPOLY]
        ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor="black", edgecolor="none", lw=0))

    def marks():
        for stroke in mark_strokes_mm(board, page):
            line(stroke[:, 0] + ox, stroke[:, 1] + oy, 0.35)

    def between_marks(y, strings):
        # one string in each stretch of the joint line between two marks
        for string, left, right in zip(strings, MARKS_AT_MM, MARKS_AT_MM[1:]):
            text(centre_x + (left + right) / 2, y, string)

    def side_notes(top, bottom, left, right):
        # halfway between the pattern and the edge of the box that every paper holds
        middle, out = (top + bottom) / 2, (CONTENT_MM[0] - s.width_mm) / 4
        text(ox - out, middle, left, rotation=90)
        text(ox + s.width_mm + out, middle, right, rotation=90)

    if page == "far":
        pattern(0)
        # Where page 2's cut edge comes to lie, and the upper halves of the marks.
        line([ox - 9, ox + s.width_mm + 9], [joint, joint], 0.12, color="0.55")
        marks()
        between_marks(
            joint - 3.6,
            (
                "▼  ROBOT SIDE.  Page 2 lies on top, its cut edge on this line  ▼",
                "▼  Line up the half marks: together they make three  ✕  ▼",
            ),
        )
        side_notes(
            oy,
            oy + s.height_mm,
            "PRINT AT 100 % (ACTUAL SIZE, NO SCALING).   CHECK WITH A RULER:   "
            f"PATTERN = {s.width_mm:.1f} mm × {s.height_mm:.1f} mm",
            f"{title}  ·  page 1 of 2: FAR  ·  ChArUco {s.squares_x}×{s.squares_y}  ·  "
            f"{s.dictionary}  ·  square {s.square_mm:.2f} mm  ·  marker {s.marker_mm:.2f} mm",
        )
        return fig

    edge = oy + board.robot_edge_mm
    # The base where it comes to stand, drawn first so that the cut line lies on top of it. Base
    # frame to page: forward is up the page, the robot's left is the page's left. Only its front
    # part fits on the page.
    window = Rectangle(
        (0, edge), page_w, (page_h + CONTENT_MM[1]) / 2 - 8.0 - edge, transform=ax.transData
    )

    def on_page(x_forward, y_left):
        return centre_x - y_left, edge + RUNNER_FRONT_MM - x_forward

    half = [on_page(x, y) for x, y in BASE_OUTLINE_MM]
    other = [on_page(x, -y) for x, y in reversed(BASE_OUTLINE_MM)]
    outline = Polygon(
        half + other, closed=True, fill=False, ec="0.45", lw=0.25 * points_per_mm, ls="--"
    )
    ax.add_patch(outline)
    outline.set_clip_path(window)
    for y_left, rear, front, width in BASE_RUNNERS_MM:
        for side in (1, -1):
            x0, y0 = on_page(front, side * y_left + width / 2)
            runner = FancyBboxPatch(
                (x0, y0),
                width,
                front - rear,
                boxstyle=f"round,pad=0,rounding_size={width / 2 - 0.01}",
                fc="0.78",
                ec="none",
            )
            ax.add_patch(runner)
            runner.set_clip_path(window)

    pattern(1)
    # The far edge: cut here; it goes onto page 1. The lower halves of the marks hang from it.
    line([0, page_w], [joint, joint], 0.3)
    marks()
    text(centre_x, joint - 4.5, "✂  CUT ALONG THIS LINE (the paper above it is not needed)  ✂", 7)
    between_marks(
        joint + 3.6,
        (
            "▲  This cut edge goes onto page 1  ▲",
            "▲  Each half mark meets its other half: three  ✕  ▲",
        ),
    )
    # The near edge with its tab: cut here; it goes against the robot.
    cut = tab_cut_mm(board)
    line(cut[:, 0] + ox, cut[:, 1] + oy, 0.3)
    text(
        centre_x,
        edge - ROBOT_MARGIN_MM / 2,
        "▼  ROBOT SIDE: the tab slides under the front of the base, between its two inner runners,"
        " until this edge meets the runners  ▼",
    )
    text(centre_x, edge + TAB_LENGTH_MM / 2 - 3, "TAB", 7)
    for side in (-1, 1):
        text(centre_x + side * 96, edge + 4.0, "✂  CUT ALONG THIS LINE, AROUND THE TAB  ✂", 7)
    notes = (
        (
            f"{title}  ·  page 2 of 2: NEAR",
            "Print both pages at 100 % (actual size, no scaling).",
            "1.  CHECK FIRST: stand the robot on the drawing. The",
            "     runners under its base must land on the grey bars.",
            "2.  Cut along the two heavy lines: the one at the top,",
            "     and this one, around the tab.",
            "3.  Lay the top edge on page 1 so that the half marks",
            "     make three ✕, every stroke running straight on",
            "     across the edge. Tape the pages together at the",
            "     sides, clear of the patterns.",
        ),
        (
            "4.  Slide the tab under the front of the base, between",
            "     the two inner runners, until the edge touches the",
            "     ends of the four front runners. Tape both pages",
            "     flat to the table.",
            "",
            "THE FRONT OF THE ROBOT'S BASE, SEEN FROM ABOVE",
            "(this part is cut away)",
            "grey bars: the runners the base stands on",
            "dashed: the base plate, 2.4 mm above the table",
        ),
    )
    for column, x in zip(notes, (centre_x - 127.0, centre_x + 62.0)):
        for row, string in enumerate(column):
            first = row == 0 and column is notes[0]
            text(
                x,
                edge + 10.0 + 3.5 * row,
                string,
                7 if first else 6.5,
                ha="left",
                weight="bold" if first else "normal",
            )
    return fig


def layout_json(board: Board) -> dict:
    """The printed layout, for people and other tools: nominal mm."""
    return {
        "frame": "board frame: origin at the FAR pattern's top-left outer corner, x right, y towards the robot",
        "papers_mm": PAPERS_MM,
        "page_origin_mm": {
            paper: {
                page: [round(v, 3) for v in page_origin_mm(board, page, paper)] for page in PAGES
            }
            for paper in PAPERS_MM
        },
        "pattern_origins_mm": board.page_origins_mm,
        "joint_line_y_mm": board.joint_mm,
        "alignment_marks_x_mm": [board.spec.width_mm / 2 + at for at in MARKS_AT_MM],
        "robot_edge_y_mm": board.robot_edge_mm,
        "tab_mm": {"half_width": TAB_HALF_WIDTH_MM, "length": TAB_LENGTH_MM},
        "runner_front_x_in_base_mm": RUNNER_FRONT_MM,
    }


def save_sheet(board: Board, folder: Path) -> tuple[dict[str, Path], Path]:
    """Write <name>_<paper>.pdf for every paper (page 1 FAR, page 2 NEAR) and <name>.json into
    folder. Returns the PDFs by paper, and the description."""
    from matplotlib.backends.backend_pdf import PdfPages

    folder.mkdir(parents=True, exist_ok=True)
    name = board.spec.name
    pdfs = {}
    for paper in PAPERS_MM:
        pdfs[paper] = folder / f"{name}_{paper}.pdf"
        metadata = {"Title": f"{name} ({paper})", "CreationDate": None}
        with PdfPages(pdfs[paper], metadata=metadata) as pages:
            for page in PAGES:
                pages.savefig(page_figure(board, page, paper))
    spec = folder / f"{name}.json"
    description = {"board": board.spec.to_json(), "layout": layout_json(board)}
    spec.write_text(json.dumps(description, indent=2) + "\n")
    return pdfs, spec


def page_image(
    board: Board, dpi: int = 150, page: str = "far", paper: str = "letter"
) -> np.ndarray:
    """A page rendered by matplotlib (same drawing as the PDF), as a grey image."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(page_figure(board, page, paper))
    canvas.figure.set_dpi(dpi)
    canvas.draw()
    return cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2GRAY)


def load_spec(path: Path) -> BoardSpec:
    return BoardSpec.from_json(json.loads(Path(path).read_text())["board"])
