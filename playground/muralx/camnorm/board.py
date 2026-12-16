"""The calibration sheet: a ChArUco board, corner detection, and the printable template.

The printed template holds three things at fixed positions relative to the robot base: the base footprint (cut it out
so the sheet hugs the base), the ChArUco board, and an outline for the colour card. Because all three come from one
print, the board-to-base offset is exact by construction.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .spec import BoardSpec, CardSpec, TemplateSpec


def make_board(spec: BoardSpec) -> cv2.aruco.CharucoBoard:
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    return cv2.aruco.CharucoBoard((spec.squares_x, spec.squares_y), spec.square_mm, spec.marker_mm, dictionary)


def corner_points_mm(spec: BoardSpec) -> np.ndarray:
    """All inner-corner positions in the board frame (mm), indexed by corner id. Shape (N, 2)."""
    return np.asarray(make_board(spec).getChessboardCorners(), dtype=np.float64)[:, :2]


def detect(image_rgb: np.ndarray, spec: BoardSpec) -> tuple[np.ndarray, np.ndarray]:
    """Detect inner corners. Returns (ids (N,), pixel positions (N, 2)); empty arrays when nothing is found."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    detector = cv2.aruco.CharucoDetector(make_board(spec))
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) == 0:
        return np.zeros(0, dtype=np.int32), np.zeros((0, 2), dtype=np.float64)
    return ids.reshape(-1).astype(np.int32), corners.reshape(-1, 2).astype(np.float64)


def board_image(spec: BoardSpec, px_per_mm: float) -> np.ndarray:
    """The board alone, RGB, at the given resolution, with no margin (one pixel = 1/px_per_mm mm)."""
    w_mm, h_mm = spec.size_mm
    size = (round(w_mm * px_per_mm), round(h_mm * px_per_mm))
    gray = make_board(spec).generateImage(size, marginSize=0, borderBits=1)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def board_to_base(template: TemplateSpec) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation taking board-frame points (mm, z=0 on the board) into the base frame (mm).

    OpenCV's board frame has z pointing *into* the board, so a sheet lying face up has board z = base -z.
    Board x -> base +y (robot's left), board y -> base +x (forward). Seen from above, the printed sheet is then
    unmirrored with its rows running away from the robot.
    """
    R = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    if template.board_origin_mm is not None:
        t = np.asarray(template.board_origin_mm, dtype=np.float64)
    else:
        raise ValueError("board_origin_mm must be set; use default_template() to derive it from the footprint")
    return R, t


def default_template(board: BoardSpec, footprint_mm: np.ndarray, table_z_mm: float,
                     gap_mm: float = 10.0) -> TemplateSpec:
    """Template with the board centred in front of the base footprint."""
    w_mm, _ = board.size_mm
    front_x = float(footprint_mm[:, 0].max())
    return TemplateSpec(gap_mm=gap_mm, board_origin_mm=(front_x + gap_mm, -w_mm / 2.0, table_z_mm),
                        paper_mm=(297.0, 420.0))


def _paper_from_base(template: TemplateSpec, footprint_mm: np.ndarray, margin_mm: float = 20.0):
    """Affine map base-frame (x, y) mm -> paper (u right, v down) mm, as seen from above with the sheet face up:
    forward (+x) runs down the paper and the robot's left (+y) to the right."""
    paper_w, _ = template.paper_mm
    x0 = float(footprint_mm[:, 0].min()) - margin_mm

    def f(pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        return np.stack([paper_w / 2.0 + pts[:, 1], pts[:, 0] - x0], axis=1)

    return f


def render_sheet(board: BoardSpec, card: CardSpec, template: TemplateSpec, footprint_mm: np.ndarray,
                 dpi: int = 300) -> tuple[np.ndarray, float]:
    """The printable template, RGB, plus its resolution in pixels per mm. Print at 100 % scale."""
    px_per_mm = dpi / 25.4
    paper_w, paper_h = template.paper_mm
    sheet = np.full((round(paper_h * px_per_mm), round(paper_w * px_per_mm), 3), 255, np.uint8)
    to_paper = _paper_from_base(template, footprint_mm)
    R, t = board_to_base(template)

    def board_to_paper(pts_board: np.ndarray) -> np.ndarray:
        pts = np.c_[np.asarray(pts_board, dtype=np.float64).reshape(-1, 2), np.zeros(len(pts_board))]
        return to_paper((pts @ R.T + t)[:, :2])

    # Board: its x axis maps to paper +u and its y axis to paper +v, so it pastes unrotated.
    img = board_image(board, px_per_mm)
    u0, v0 = board_to_paper(np.array([[0.0, 0.0]]))[0] * px_per_mm
    r0, c0 = round(v0), round(u0)
    if r0 < 0 or c0 < 0 or r0 + img.shape[0] > sheet.shape[0] or c0 + img.shape[1] > sheet.shape[1]:
        raise ValueError("board does not fit on the paper; use a larger paper_mm")
    sheet[r0:r0 + img.shape[0], c0:c0 + img.shape[1]] = img

    def poly(paper_mm: np.ndarray, thickness: int = 3) -> None:
        pts = np.round(paper_mm * px_per_mm).astype(np.int32)
        cv2.polylines(sheet, [pts], isClosed=True, color=(0, 0, 0), thickness=thickness)

    # Base footprint: cut along this line, plus a slit to the back edge so the sheet slides around a clamped base.
    hull = cv2.convexHull(footprint_mm.astype(np.float32)).reshape(-1, 2)
    fp = to_paper(hull)
    poly(fp)
    back = fp[np.argmin(fp[:, 1])]
    cv2.line(sheet, tuple(np.round(back * px_per_mm).astype(int)), (round(back[0] * px_per_mm), 0), (0, 0, 0), 3)

    # Colour card outline and patch centres.
    cx, cy = card.origin_mm
    corners = np.array([[cx, cy], [cx + card.width_mm, cy], [cx + card.width_mm, cy + card.height_mm],
                        [cx, cy + card.height_mm]])
    poly(board_to_paper(corners))
    for p in board_to_paper(np.array(card.patch_centres_board_mm())):
        c = tuple(np.round(p * px_per_mm).astype(int))
        cv2.drawMarker(sheet, c, (160, 160, 160), cv2.MARKER_CROSS, round(3 * px_per_mm), 1)

    cv2.putText(sheet, "camnorm template - print at 100% (no fit-to-page); check one square with a ruler",
                (round(10 * px_per_mm), sheet.shape[0] - round(8 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX,
                0.8 * px_per_mm / 11.8, (0, 0, 0), 2)
    return sheet, px_per_mm


def save_sheet_pdf(sheet: np.ndarray, paper_mm: tuple[float, float], path: str | Path) -> None:
    """Save the sheet as a one-page PDF at exact physical size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w_in, h_in = paper_mm[0] / 25.4, paper_mm[1] / 25.4
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(sheet, interpolation="nearest")
    ax.set_axis_off()
    fig.savefig(path, dpi=300)
    plt.close(fig)
