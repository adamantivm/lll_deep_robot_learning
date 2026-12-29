"""The calibration target: a ChArUco board (a chessboard with an ArUco marker in every white square)
on a US-letter sheet. One geometry description feeds the PDF, the test renderer and the detector.
A second page is a spacer to cut out: it puts the sheet at a known place in front of the robot.

Board frame, in metres: origin at the outer corner of the board that is top-left on the printed page,
x to the right, y down the page (towards the edge marked ROBOT SIDE), z into the table.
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

LETTER_MM = (215.9, 279.4)
# Top-left corner of the board on the page. Not centred vertically: the wider bottom margin holds the
# centring ruler, clear of the unprintable strip that some printers have at the bottom.
BOARD_ORIGIN_ON_PAGE_MM = (20.45, 12.0)
MARKER_CELLS = 6  # a 4x4 marker plus its one-cell black border
DEFAULT_SPEC_NAME = "charuco_5x7_35mm_letter"  # the tracked sheet in fiducial/
# CharucoDetector reports chessboard corners half a pixel right and down of the pixel-centre
# convention; its marker corners are already pixel centres (measured; pinned by tests/test_board.py).
_CHESSBOARD_OFFSET_PX = 0.5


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

# ---- the spacer (page 2): a strip between the sheet and the robot
#
# Its far edge is cut along a printed line and laid on the target sheet at the ends of the short
# ticks of the ROBOT SIDE ruler, which are printed with the board, so neither sheet's paper edge
# (which a printer places a millimetre or two off) is involved. Its near edge is pushed against the
# ends of the four foremost runners; a tab between the two innermost runners centres it.
RULER_GAP_MM = 1.5  # from the board's robot-side edge to where the ruler's ticks begin
SHORT_TICK_MM = 1.5  # the ruler's shortest ticks: the spacer's far edge lies at their ends
SPACER_GAP_MM = 50.0  # the gap between base and sheet that the spacer sets (collect.py's default)
SPACER_TOP_ON_PAGE_MM = 22.0  # the line to cut along, from the top of page 2
TAB_HALF_WIDTH_MM = 14.0  # the innermost runners' inner faces are 14.375 mm off the centre line
TAB_LENGTH_MM = 45.0  # reaches 31 mm in between the innermost runners
TAB_TAPER_MM = (8.0, 4.0)  # the tab's end narrows over this length, by this much on each side


def spacer_length_mm(spec: BoardSpec) -> float:
    """From the spacer's far edge (on the ruler) to its near edge (against the runners): what
    leaves SPACER_GAP_MM between the front of the base plate and the nominal ROBOT SIDE paper edge,
    the gap that _planner.sheet_pose speaks of."""
    board_edge_to_paper_edge = LETTER_MM[1] - BOARD_ORIGIN_ON_PAGE_MM[1] - spec.height_mm
    board_edge_to_plate = board_edge_to_paper_edge + SPACER_GAP_MM
    return board_edge_to_plate + (PLATE_FRONT_MM - RUNNER_FRONT_MM) - RULER_GAP_MM - SHORT_TICK_MM


@dataclass(frozen=True)
class BoardSpec:
    squares_x: int = 5
    squares_y: int = 7
    square_mm: float = 35.0
    marker_mm: float = 26.0
    dictionary: str = "DICT_4X4_50"
    version: int = 1
    # What the printed board measures between the outer edges of its squares. None means nominal.
    measured_width_mm: float | None = None
    measured_height_mm: float | None = None

    @property
    def width_mm(self) -> float:
        return self.squares_x * self.square_mm

    @property
    def height_mm(self) -> float:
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
        return f"charuco_{self.squares_x}x{self.squares_y}_{self.square_mm:g}mm_letter"

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> BoardSpec:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class Board:
    """Geometry of a BoardSpec: where the corners, markers and black areas are."""

    def __init__(self, spec: BoardSpec | None = None):
        self.spec = spec or BoardSpec()
        s = self.spec
        self.cv_dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, s.dictionary))
        # Nominal size in metres. Detection does not depend on the metric size; the measured print
        # scale is applied to the points handed to the solver (corner_points, marker_points).
        self.cv_board = cv2.aruco.CharucoBoard(
            (s.squares_x, s.squares_y), s.square_mm * 1e-3, s.marker_mm * 1e-3, self.cv_dictionary
        )

    @cached_property
    def _scale3(self) -> np.ndarray:
        return np.array([*self.spec.scale, 1.0])

    @cached_property
    def corner_points(self) -> np.ndarray:
        """(N, 3) inner chessboard corners in the board frame, metres. Row index = corner id."""
        return np.asarray(self.cv_board.getChessboardCorners(), float).reshape(-1, 3) * self._scale3

    @cached_property
    def marker_ids(self) -> np.ndarray:
        return np.asarray(self.cv_board.getIds()).reshape(-1)

    @cached_property
    def marker_points(self) -> np.ndarray:
        """(M, 4, 3) marker corners (top-left, top-right, bottom-right, bottom-left), metres."""
        pts = np.array([np.asarray(p, float).reshape(4, 3) for p in self.cv_board.getObjPoints()])
        return pts * self._scale3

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

    @cached_property
    def hover_targets(self) -> np.ndarray:
        """(3, 3) centres of the crosshairs printed in the margins, board frame, metres."""
        s = self.spec
        side = BOARD_ORIGIN_ON_PAGE_MM[0] / 2
        mm = np.array(
            [
                [-side, s.square_mm, 0.0],
                [-side, s.height_mm - s.square_mm, 0.0],
                [s.width_mm + side, s.height_mm / 2, 0.0],
            ]
        )
        return mm * 1e-3 * self._scale3

    @cached_property
    def black_rects_mm(self) -> np.ndarray:
        """(K, 4) x, y, width, height of every black area, nominal mm in the board frame."""
        s = self.spec
        # Which squares are black is read from OpenCV's own drawing, so that the sheet can never
        # disagree with the detector about the pattern. The probe point sits in the white rim that
        # surrounds a marker, so a marker square reads white whatever its bits are.
        px = 40
        image = self.cv_board.generateImage((s.squares_x * px, s.squares_y * px))
        probe = max(1, int(px * (s.square_mm - s.marker_mm) / s.square_mm / 4))
        rects = [
            (i * s.square_mm, j * s.square_mm, s.square_mm, s.square_mm)
            for j in range(s.squares_y)
            for i in range(s.squares_x)
            if image[j * px + probe, i * px + probe] < 128
        ]
        cell = s.marker_mm / MARKER_CELLS
        nominal = np.array([np.asarray(p).reshape(4, 3) for p in self.cv_board.getObjPoints()])
        for marker_id, corners in zip(self.marker_ids, nominal * 1e3):
            bits = self.cv_dictionary.generateImageMarker(int(marker_id), MARKER_CELLS)
            x0, y0 = corners[0, :2]
            rects += [
                (x0 + c * cell, y0 + r * cell, cell, cell)
                for r in range(MARKER_CELLS)
                for c in range(MARKER_CELLS)
                if bits[r, c] < 128
            ]
        return np.array(rects)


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
        self._detector = cv2.aruco.CharucoDetector(
            board.cv_board, cv2.aruco.CharucoParameters(), params
        )

    def detect(self, image: np.ndarray) -> Detection:
        """Find the board in a grey or BGR image. Returns an empty Detection when it is not seen."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, marker_corners, marker_ids = self._detector.detectBoard(gray)
        if ids is None or len(ids) == 0:
            ids, corners = np.zeros(0, int), np.zeros((0, 2))
        else:
            ids = np.asarray(ids).reshape(-1)
            corners = np.asarray(corners, float).reshape(-1, 2) - _CHESSBOARD_OFFSET_PX
        if marker_ids is None or len(marker_ids) == 0:
            marker_ids, marker_corners = np.zeros(0, int), np.zeros((0, 4, 2))
        else:
            marker_ids = np.asarray(marker_ids).reshape(-1)
            marker_corners = np.asarray(marker_corners, float).reshape(-1, 4, 2)
        return Detection(ids, corners, marker_ids, marker_corners)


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

    def project(points):
        in_camera = points @ R.T + t
        depth = in_camera[..., 2]
        pixels = intrinsics.project(np.where(depth[..., None] > 1e-3, in_camera, [0.0, 0.0, 1.0]))
        inside = (
            (depth > 0.03)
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
    """Grey image of the board alone on white, anti-aliased, for tests and previews.

    Board point (x, y) mm lands at pixel ((x + margin_mm) * px_per_mm - 0.5, same for y).
    """
    oversample = max(1, round(24 / px_per_mm))
    fine = px_per_mm * oversample
    s = board.spec
    size = lambda mm: round((mm + 2 * margin_mm) * px_per_mm) * oversample
    canvas = np.full((size(s.height_mm), size(s.width_mm)), 255, np.uint8)
    for x, y, w, h in board.black_rects_mm:
        c0, r0 = round((x + margin_mm) * fine), round((y + margin_mm) * fine)
        c1, r1 = round((x + w + margin_mm) * fine), round((y + h + margin_mm) * fine)
        canvas[r0:r1, c0:c1] = 0
    out = (canvas.shape[1] // oversample, canvas.shape[0] // oversample)
    return cv2.resize(canvas, out, interpolation=cv2.INTER_AREA)


def page_figure(board: Board):
    """The printable sheet as a matplotlib Figure, in page millimetres with y down."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, PathPatch
    from matplotlib.path import Path as MplPath

    s = board.spec
    page_w, page_h = LETTER_MM
    ox, oy = BOARD_ORIGIN_ON_PAGE_MM
    if ox + s.width_mm > page_w or oy + s.height_mm > page_h:
        raise ValueError(f"a {s.width_mm:g} x {s.height_mm:g} mm board does not fit on the sheet")
    fig = Figure(figsize=(page_w / 25.4, page_h / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, page_w)
    ax.set_ylim(page_h, 0)
    ax.axis("off")
    points_per_mm = 72 / 25.4

    # Every black area in ONE path: abutting rectangles then share their edges exactly and no
    # hairline can appear between them, as it could with separate patches.
    vertices, codes = [], []
    for x, y, w, h in board.black_rects_mm:
        x, y = x + ox, y + oy
        vertices += [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
        codes += [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(vertices, codes), facecolor="black", edgecolor="none", lw=0))

    def line(x0, y0, x1, y1, width_mm=0.2):
        ax.plot(
            [x0, x1], [y0, y1], color="black", lw=width_mm * points_per_mm, solid_capstyle="butt"
        )

    def text(x, y, string, size, **kwargs):
        ax.text(x, y, string, fontsize=size, ha="center", va="center", color="black", **kwargs)

    centre_x = ox + s.width_mm / 2
    text(
        centre_x,
        oy / 2 + 1.5,
        f"SO-101 calibration target v{s.version}  ·  ChArUco {s.squares_x}×{s.squares_y}"
        f"  ·  {s.dictionary}  ·  square {s.square_mm:.2f} mm  ·  marker {s.marker_mm:.2f} mm"
        "  ·  FAR SIDE",
        6.5,
    )
    text(
        ox / 2,
        oy + s.height_mm / 2,
        "PRINT AT 100 % (ACTUAL SIZE, NO SCALING).   CHECK WITH A RULER:   "
        f"BOARD = {s.width_mm:.1f} mm × {s.height_mm:.1f} mm",
        6.5,
        rotation=90,
    )

    # Robot side: a ruler centred on the board, to centre the sheet on the robot's base.
    top = oy + s.height_mm + RULER_GAP_MM
    for mm in range(-60, 61):
        length = 3.5 if mm % 10 == 0 else 2.5 if mm % 5 == 0 else SHORT_TICK_MM
        line(centre_x + mm, top, centre_x + mm, top + (7.0 if mm == 0 else length), 0.15)
        if mm % 10 == 0 and mm != 0:
            text(centre_x + mm, top + 5.0, str(abs(mm)), 5)
    text(
        centre_x,
        top + 9.3,
        "▼  ROBOT SIDE: this edge towards the robot, centre mark on the robot's centre line  ▼",
        6.5,
    )

    for index, target in enumerate(board.hover_targets[:, :2] / board.spec.scale * 1e3, start=1):
        x, y = target[0] + ox, target[1] + oy
        line(x - 6, y, x + 6, y, 0.15)
        line(x, y - 6, x, y + 6, 0.15)
        for radius in (2.0, 4.0):
            ax.add_patch(Circle((x, y), radius, fill=False, lw=0.15 * points_per_mm, color="black"))
        text(x + 4.6, y - 5.2, f"T{index}", 5)
    return fig


def spacer_cut_mm(spec: BoardSpec) -> np.ndarray:
    """(n, 2) the spacer's near edge on page 2, from the left paper edge to the right one: straight,
    with the tab in the middle. Page millimetres, y down (towards the robot)."""
    centre = LETTER_MM[0] / 2
    edge = SPACER_TOP_ON_PAGE_MM + spacer_length_mm(spec)
    half, (taper, narrow) = TAB_HALF_WIDTH_MM, TAB_TAPER_MM
    down = [
        (-half, edge),
        (-half, edge + TAB_LENGTH_MM - taper),
        (-half + narrow, edge + TAB_LENGTH_MM),
    ]
    up = [(-x, y) for x, y in reversed(down)]
    return np.array([(0.0, edge), *[(centre + x, y) for x, y in down + up], (LETTER_MM[0], edge)])


def spacer_figure(board: Board):
    """Page 2: the spacer to cut out, with the base drawn where it comes to stand."""
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch, Polygon

    s = board.spec
    page_w, page_h = LETTER_MM
    fig = Figure(figsize=(page_w / 25.4, page_h / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, page_w)
    ax.set_ylim(page_h, 0)
    ax.axis("off")
    points_per_mm = 72 / 25.4
    centre_x = page_w / 2
    top = SPACER_TOP_ON_PAGE_MM
    edge = top + spacer_length_mm(s)

    def line(xs, ys, width_mm=0.2, **kwargs):
        ax.plot(xs, ys, color="black", lw=width_mm * points_per_mm, solid_capstyle="butt", **kwargs)

    def text(x, y, string, size, **kwargs):
        kwargs = {"ha": "center", "va": "center", "color": "black", **kwargs}
        ax.text(x, y, string, fontsize=size, **kwargs)

    # The base where it comes to stand, drawn first so that the cut lines lie on top of it. Base
    # frame to page: forward is up the page, the robot's left is the page's left.
    def on_page(x_forward, y_left):
        return centre_x - y_left, edge + RUNNER_FRONT_MM - x_forward

    half = [on_page(x, y) for x, y in BASE_OUTLINE_MM]
    other = [on_page(x, -y) for x, y in reversed(BASE_OUTLINE_MM)]
    ax.add_patch(
        Polygon(half + other, closed=True, fill=False, ec="0.45", lw=0.25 * points_per_mm, ls="--")
    )
    for y_left, rear, front, width in BASE_RUNNERS_MM:
        for side in (1, -1):
            x0, y0 = on_page(front, side * y_left + width / 2)
            ax.add_patch(
                FancyBboxPatch(
                    (x0, y0),
                    width,
                    front - rear,
                    boxstyle=f"round,pad=0,rounding_size={width / 2 - 0.01}",
                    fc="0.78",
                    ec="none",
                )
            )

    # The far edge: cut here; it goes onto the target sheet's ruler.
    line([0, page_w], [top, top], 0.3)
    for mm in range(-60, 61):
        length = 3.5 if mm % 10 == 0 else 2.5 if mm % 5 == 0 else SHORT_TICK_MM
        x = centre_x + mm
        line([x, x], [top, top + (7.0 if mm == 0 else length)], 0.15)
        if mm % 10 == 0 and mm != 0:
            text(x, top + 5.0, str(abs(mm)), 5)
    text(
        centre_x,
        top - 4.0,
        "✂  CUT ALONG THIS LINE (the paper above it is not needed)  ✂",
        7,
    )
    # The near edge with its tab: cut here; it goes against the robot.
    cut = spacer_cut_mm(s)
    line(cut[:, 0], cut[:, 1], 0.3, solid_joinstyle="miter")
    text(
        centre_x + 62,
        edge - 3.0,
        "✂  CUT ALONG THIS LINE, AROUND THE TAB  ✂",
        7,
    )
    text(centre_x, edge + TAB_LENGTH_MM / 2 - 3, "TAB", 7)

    steps = [
        f"SO-101 calibration target v{s.version}, page 2: SPACER. It sets the sheet {SPACER_GAP_MM:g} mm in front of the base, square and centred.",
        "Print at 100 % (actual size), like page 1.",
        "1.  CHECK FIRST: stand the robot on the drawing below. The runners under its base must land on the grey bars.",
        "2.  Cut along the two heavy lines. Keep the strip between them, with its tab.",
        "3.  Lay the strip on the target sheet, over its ROBOT SIDE margin: this strip's top edge at the ENDS OF THE",
        "     SHORT TICKS of the sheet's ruler, its own ticks in line with the sheet's, centre mark on centre mark. Tape it.",
        "4.  Slide the tab under the front of the base, between the two inner runners, until the edge touches",
        "     the ends of the four front runners. Tape the sheet to the table.",
    ]
    for row, string in enumerate(steps):
        text(
            12.0,
            top + 14.0 + 4.6 * row,
            string,
            7 if row else 8,
            ha="left",
            weight="bold" if row == 0 else "normal",
        )
    text(
        centre_x,
        edge + RUNNER_FRONT_MM + 30.0,
        "THE ROBOT'S BASE, SEEN FROM ABOVE (this part is cut away)\n"
        "grey bars: the runners it stands on  ·  dashed: the base plate, 2.4 mm above the table",
        6.5,
    )
    return fig


def save_sheet(board: Board, folder: Path) -> tuple[Path, Path]:
    """Write <name>.pdf (the target, then the spacer) and <name>.json into folder."""
    from matplotlib.backends.backend_pdf import PdfPages

    folder.mkdir(parents=True, exist_ok=True)
    pdf = folder / f"{board.spec.name}.pdf"
    with PdfPages(pdf, metadata={"Title": board.spec.name, "CreationDate": None}) as pages:
        pages.savefig(page_figure(board))
        pages.savefig(spacer_figure(board))
    spec = folder / f"{board.spec.name}.json"
    layout = {
        "page_mm": LETTER_MM,
        "board_origin_on_page_mm": BOARD_ORIGIN_ON_PAGE_MM,
        "hover_targets_board_mm": (board.hover_targets[:, :2] / board.spec.scale * 1e3).tolist(),
        "spacer": {
            "gap_mm": SPACER_GAP_MM,
            "length_mm": round(spacer_length_mm(board.spec), 3),
            "board_edge_to_runner_ends_mm": round(
                spacer_length_mm(board.spec) + RULER_GAP_MM + SHORT_TICK_MM, 3
            ),
        },
    }
    spec.write_text(json.dumps({"board": board.spec.to_json(), "layout": layout}, indent=2) + "\n")
    return pdf, spec


def page_image(board: Board, dpi: int = 150, spacer: bool = False) -> np.ndarray:
    """The sheet (or its spacer page) rendered by matplotlib (same drawing as the PDF), as a grey
    image."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(spacer_figure(board) if spacer else page_figure(board))
    canvas.figure.set_dpi(dpi)
    canvas.draw()
    return cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2GRAY)


def load_spec(path: Path) -> BoardSpec:
    return BoardSpec.from_json(json.loads(Path(path).read_text())["board"])
