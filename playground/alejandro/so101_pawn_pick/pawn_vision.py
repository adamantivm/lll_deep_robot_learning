"""Find the Quoridor board and the orange pawn in camera images.

Board: a 9x9 grid of dark grey-green tiles separated by reddish grooves. Tiles are found by
colour (the grooves and the frame are red-brown, the tiles are not), then a lattice is fitted
to their centres, giving a homography between board coordinates and image pixels.

Board coordinates: (col, row) in squares, square centres at integers 0..8. col grows to the
right of the overhead image and row grows downwards (row 0 is the side nearest the robot
when the robot is at the top of the picture). The overhead camera only needs to be roughly
aligned with the board (within ~30 degrees), so that "right" and "down" stay unambiguous.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

BOARD_SQUARES = 9

# Pawn colour (OpenCV HSV, hue 0-180). The pawn measured H 15, S 234, V 122 on the overhead camera.
PAWN_HSV_LOW = (4, 120, 70)
PAWN_HSV_HIGH = (28, 255, 255)


@dataclass
class Board:
    H: np.ndarray  # 3x3, board (col, row) -> image pixel
    Hinv: np.ndarray
    tiles_found: int
    pitch_px: float  # mean square spacing in pixels

    def to_pixel(self, col: float, row: float) -> tuple[float, float]:
        p = self.H @ np.array([col, row, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def to_board(self, u: float, v: float) -> tuple[float, float]:
        p = self.Hinv @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def outline(self, margin: float = 0.5) -> np.ndarray:
        """Image polygon around the 9x9 squares, `margin` squares outside the outer centres."""
        lo, hi = -margin, BOARD_SQUARES - 1 + margin
        return np.array([self.to_pixel(c, r) for c, r in ((lo, lo), (hi, lo), (hi, hi), (lo, hi))], np.float32)

    def centres(self) -> list[tuple[float, float]]:
        return [self.to_pixel(c, r) for r in range(BOARD_SQUARES) for c in range(BOARD_SQUARES)]


@dataclass
class Pawn:
    u: float  # image pixel of the centre of the orange blob
    v: float
    radius: float  # radius of a circle with the blob's area, in pixels
    area: float
    clipped: bool = False  # touches the picture's edge: position and size are not reliable


def square_name(col: float, row: float) -> str:
    """Name a square like a chess board: columns a-i left to right, rows 1-9 from the robot side."""
    c, r = int(round(col)), int(round(row))
    if not (0 <= c < BOARD_SQUARES and 0 <= r < BOARD_SQUARES):
        return "off the board"
    return f"{'abcdefghi'[c]}{r + 1}"


# --------------------------------------------------------------------------- board


def _tile_centres(image: np.ndarray, redness: int) -> tuple[np.ndarray, float]:
    """Centres of tile-shaped dark, not-red blobs, and their typical side length (pixels)."""
    scale = image.shape[1] / 1920
    blur = cv2.GaussianBlur(image, (3, 3), 0).astype(np.int16)
    b, g, r = blur[:, :, 0], blur[:, :, 1], blur[:, :, 2]
    mask = ((r - g) < redness) & (np.maximum(np.maximum(b, g), r) < 90)
    mask = mask.astype(np.uint8) * 255
    k = 5 if scale > 0.8 else 3
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 150 * scale * scale:
            continue
        (cx, cy), (w, h), _ = cv2.minAreaRect(c)
        if min(w, h) < 1:
            continue
        if max(w, h) / min(w, h) < 1.35 and area / (w * h) > 0.75:
            found.append((cx, cy, area))
    if len(found) < 4:
        return np.zeros((0, 2)), 0.0
    areas = np.array([f[2] for f in found])
    median = float(np.median(areas))
    keep = [(f[0], f[1]) for f in found if 0.6 * median < f[2] < 1.5 * median]
    return np.array(keep, dtype=np.float64), float(np.sqrt(median))


def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def _fit_lattice(centres: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Give each centre integer lattice indices; return (indices, homography indices->pixels)."""
    n = len(centres)
    if n < 12:
        return None
    diff = centres[None, :, :] - centres[:, None, :]
    dist = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dist, np.inf)
    pitch = float(np.median(dist.min(axis=1)))
    near = (dist > 0.75 * pitch) & (dist < 1.3 * pitch)
    vecs = diff[near]
    horiz = vecs[np.abs(vecs[:, 0]) > np.abs(vecs[:, 1])]
    vert = vecs[np.abs(vecs[:, 1]) >= np.abs(vecs[:, 0])]
    if len(horiz) < 4 or len(vert) < 4:
        return None
    horiz = horiz * np.sign(horiz[:, :1])  # all pointing right
    vert = vert * np.sign(vert[:, 1:2])  # all pointing down
    basis = np.column_stack([np.median(horiz, axis=0), np.median(vert, axis=0)])
    origin = centres[np.argmin(np.linalg.norm(centres - centres.mean(axis=0), axis=1))]
    idx = np.rint((centres - origin) @ np.linalg.inv(basis).T)

    H = None
    for _ in range(3):  # refine: perspective makes the spacing vary a little across the board
        H, inliers = cv2.findHomography(idx.astype(np.float32), centres.astype(np.float32), cv2.RANSAC, 0.25 * pitch)
        if H is None:
            return None
        idx = np.rint(_apply(np.linalg.inv(H), centres))
    resid = np.linalg.norm(_apply(H, idx) - centres, axis=1)
    good = resid < 0.25 * pitch
    # two blobs claiming one square: keep the better one
    best: dict[tuple[int, int], int] = {}
    for i in np.flatnonzero(good):
        key = (int(idx[i, 0]), int(idx[i, 1]))
        if key not in best or resid[i] < resid[best[key]]:
            best[key] = i
    keep = np.array(sorted(best.values()))
    return idx[keep], centres[keep]


def find_board(image: np.ndarray) -> Board | None:
    """Locate the 9x9 grid. Returns None when no full grid is visible."""
    best = None
    for redness in (8, 6, 11, 5, 14):  # the tiles' redness threshold depends on the lighting
        centres, _ = _tile_centres(image, redness)
        fit = _fit_lattice(centres)
        if fit is None:
            continue
        idx, pts = fit
        (cmin, rmin), (cmax, rmax) = idx.min(axis=0), idx.max(axis=0)
        if cmax - cmin != BOARD_SQUARES - 1 or rmax - rmin != BOARD_SQUARES - 1:
            continue  # part of the grid is hidden, or something else got in
        idx = idx - [cmin, rmin]
        H, _ = cv2.findHomography(idx.astype(np.float32), pts.astype(np.float32), 0)
        if H is None:
            continue
        if best is None or len(pts) > best.tiles_found:
            spacing = np.linalg.norm(_apply(H, np.array([[4.0, 4.0], [5.0, 4.0], [4.0, 5.0]])) - _apply(H, np.array([[4.0, 4.0]])), axis=1)[1:]
            best = Board(H=H, Hinv=np.linalg.inv(H), tiles_found=len(pts), pitch_px=float(spacing.mean()))
        if best.tiles_found >= 70:
            break
    return best


# --------------------------------------------------------------------------- pawn


def find_pawns(
    image: np.ndarray,
    region: np.ndarray | None = None,
    min_area: float = 0.0,
    min_saturation: int = 140,
    min_roundness: float = 0.65,
    hue: tuple[int, int] = (PAWN_HSV_LOW[0], PAWN_HSV_HIGH[0]),
    min_value: int = PAWN_HSV_LOW[2],
) -> list[Pawn]:
    """Round, strongly orange blobs, largest first, optionally only inside the polygon `region`.

    The pawn measured saturation 234 (10th percentile 223) and roundness 0.89 from above. Skin
    is orange too but much less saturated, and hands are rarely round.
    """
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (hue[0], min_saturation, min_value), (hue[1], 255, 255))
    if region is not None:
        inside = np.zeros_like(mask)
        cv2.fillPoly(inside, [np.round(region).astype(np.int32)], 255)
        mask &= inside
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < max(min_area, 12):
            continue
        perimeter = cv2.arcLength(c, True)
        roundness = 4 * np.pi * area / (perimeter * perimeter) if perimeter else 0
        if roundness < min_roundness:
            continue
        m = cv2.moments(c)
        x, y, w, h = cv2.boundingRect(c)
        clipped = x <= 1 or y <= 1 or x + w >= image.shape[1] - 1 or y + h >= image.shape[0] - 1
        found.append(Pawn(m["m10"] / m["m00"], m["m01"] / m["m00"], float(np.sqrt(area / np.pi)), float(area), clipped))
    return sorted(found, key=lambda p: -p.area)


def find_pawn(image: np.ndarray, region: np.ndarray | None = None, min_area: float = 0.0) -> Pawn | None:
    """Largest round orange blob (see find_pawns)."""
    found = find_pawns(image, region, min_area)
    return found[0] if found else None


# Claw camera: it sees the pawn pale (saturation 80-120) and from an angle, top and body side
# by side (roundness 0.75). The board's grooves stay under saturation 52 and brightness 100.
CLAW_PAWN = dict(hue=(4, 22), min_saturation=60, min_value=85, min_roundness=0.55)

# Overhead camera: the pawn's radius was 0.29 of the square spacing.
PAWN_RADIUS_RANGE = (0.15, 0.45)  # in square spacings


def locate_pawn_on_board(
    image: np.ndarray, known_board: Board | None = None, near: tuple[float, float] | None = None
) -> tuple[Board | None, Pawn | None, tuple[float, float] | None, str]:
    """Overhead camera: the board, the pawn, its board coordinates, and a reason when missing.

    When the grid is partly hidden (by the arm or a hand), `known_board` (the last grid found)
    is used instead, so the pawn can still be seen. Only blobs of a pawn's size count; if
    several do, the one nearest `near` (board coordinates) wins, else the roundest-largest.
    """
    board = find_board(image) or known_board
    if board is None:
        return None, None, None, "board not found (is part of it hidden?)"
    pitch = board.pitch_px
    lo, hi = PAWN_RADIUS_RANGE
    found = [
        p
        for p in find_pawns(image, region=board.outline(0.5), min_area=np.pi * (lo * pitch) ** 2, min_saturation=170, min_roundness=0.72)
        if p.radius <= hi * pitch
    ]
    if not found:
        return board, None, None, "no orange pawn on the board"
    if near is not None:
        pawn = min(found, key=lambda p: math.dist(board.to_board(p.u, p.v), near))
    else:
        pawn = found[0]
    return board, pawn, board.to_board(pawn.u, pawn.v), ""


def draw_board(image: np.ndarray, board: Board | None, pawn: Pawn | None, where: tuple[float, float] | None) -> np.ndarray:
    """Debug picture: square centres and the pawn."""
    out = image.copy()
    if board is not None:
        for u, v in board.centres():
            cv2.circle(out, (int(u), int(v)), 3, (0, 255, 0), -1)
        cv2.polylines(out, [np.round(board.outline(0.5)).astype(np.int32)], True, (0, 255, 0), 1)
    if pawn is not None:
        cv2.circle(out, (int(pawn.u), int(pawn.v)), int(pawn.radius) + 4, (255, 255, 0), 2)
        if where is not None:
            text = f"{square_name(*where)} ({where[0]:.2f}, {where[1]:.2f})"
            cv2.putText(out, text, (int(pawn.u) + 20, int(pawn.v) - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    return out
