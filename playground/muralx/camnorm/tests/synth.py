"""Synthetic camera images with exact, known geometry: textured planes through real lens distortion."""

from __future__ import annotations

import functools

import cv2
import numpy as np

from camnorm import board as board_mod
from camnorm.spec import BoardSpec, CardSpec, TemplateSpec

# Base-plane texture extent (mm) and resolution.
X0, X1, Y0, Y1 = -250.0, 550.0, -400.0, 400.0
TEX_PX_PER_MM = 2.0


def look_at(cam_pos_mm, target_mm, roll_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV extrinsics (R base->cam, t mm) for a camera at cam_pos looking at target, z up in the world."""
    c, p = np.asarray(cam_pos_mm, float), np.asarray(target_mm, float)
    z = (p - c) / np.linalg.norm(p - c)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0.0, -1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in base frame
    r = np.radians(roll_deg)
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    R = Rz @ R
    return R, -R @ c


def K_from(f: float, size=(640, 480)) -> np.ndarray:
    w, h = size
    return np.array([[f, 0.0, (w - 1) / 2.0 + 3.0], [0.0, f * 1.002, (h - 1) / 2.0 - 2.0], [0.0, 0.0, 1.0]])


@functools.lru_cache(maxsize=16)
def _distort_maps(K_t: tuple, D_t: tuple, size: tuple) -> tuple[np.ndarray, np.ndarray]:
    K, D = np.array(K_t).reshape(3, 3), np.array(D_t)
    w, h = size
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    und = cv2.undistortPoints(np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
    return und[:, 0].reshape(h, w).astype(np.float32), und[:, 1].reshape(h, w).astype(np.float32)


def distort(img_und: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Turn an ideal pinhole image into what a lens with distortion D records."""
    h, w = img_und.shape[:2]
    mx, my = _distort_maps(tuple(K.ravel()), tuple(np.asarray(D, float).ravel()), (w, h))
    return cv2.remap(img_und, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def plane_view(tex: np.ndarray, T_tex_to_plane: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray,
               size=(640, 480), z0: float = 0.0, background=(30, 30, 30)) -> np.ndarray:
    """Undistorted view of a textured plane z = z0 (plane coords in mm) through camera (K, R, t)."""
    Hp = K @ np.c_[R[:, 0], R[:, 1], R[:, 2] * z0 + t]
    return cv2.warpPerspective(tex, Hp @ T_tex_to_plane, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=background)


def tex_to_base() -> np.ndarray:
    s = TEX_PX_PER_MM
    return np.array([[1 / s, 0.0, X0], [0.0, 1 / s, Y0], [0.0, 0.0, 1.0]])


PATCH_COLOURS = np.array([
    [115, 82, 68], [194, 150, 130], [98, 122, 157], [87, 108, 67], [133, 128, 177], [103, 189, 170],
    [214, 126, 44], [80, 91, 166], [193, 90, 99], [94, 60, 108], [157, 188, 64], [224, 163, 46],
    [56, 61, 150], [70, 148, 73], [175, 54, 60], [231, 199, 31], [187, 86, 149], [8, 133, 161],
    [243, 243, 242], [200, 200, 200], [160, 160, 160], [122, 122, 121], [85, 85, 85], [52, 52, 52]], np.uint8)


def table_texture(board: BoardSpec, card: CardSpec, template: TemplateSpec, footprint_mm: np.ndarray,
                  desk_seed: int = 0, clutter: list[tuple] | None = None, with_sheet: bool = True) -> np.ndarray:
    """Base-plane texture: desk, printed template (board, outlines), colour card, clutter.

    clutter: list of (x_mm, y_mm, w_mm, h_mm, (r, g, b)) rectangles on the table.
    """
    s = TEX_PX_PER_MM
    rows, cols = round((Y1 - Y0) * s), round((X1 - X0) * s)  # rows run along base y, columns along base x
    rng = np.random.default_rng(desk_seed)
    base_col = rng.integers(90, 190, 3)
    noise = cv2.resize(rng.normal(0, 12, (rows // 40, cols // 40, 3)), (cols, rows), interpolation=cv2.INTER_CUBIC)
    tex = np.clip(base_col + noise, 0, 255).astype(np.uint8)

    if with_sheet:  # printed sheet and colour card (removed after the sheet photos)
        # tex pixel (u, v) <-> base (x = X0 + u/s, y = Y0 + v/s): u is the column (x), v the row (y).
        sheet, pp = board_mod.render_sheet(board, card, template, footprint_mm, dpi=150)
        paper_w = template.paper_mm[0]
        x0p = float(footprint_mm[:, 0].min()) - 20.0
        # paper px (pu, pv): base x = pv/pp + x0p, base y = pu/pp - paper_w/2
        A = np.array([[0.0, s / pp, s * (x0p - X0)], [s / pp, 0.0, s * (-paper_w / 2.0 - Y0)]])
        warped = cv2.warpAffine(sheet, A, (tex.shape[1], tex.shape[0]), flags=cv2.INTER_AREA,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        on_paper = cv2.warpAffine(np.full(sheet.shape[:2], 255, np.uint8), A, (tex.shape[1], tex.shape[0]),
                                  flags=cv2.INTER_NEAREST) > 0
        tex[on_paper] = warped[on_paper]

        # Colour card on its outline.
        R, t = board_mod.board_to_base(template)

        def b2tex(pts):
            p = np.c_[np.asarray(pts, float), np.zeros(len(pts))] @ R.T + t
            return np.stack([(p[:, 0] - X0) * s, (p[:, 1] - Y0) * s], 1)

        cx, cy = card.origin_mm
        corners = [[cx, cy], [cx + card.width_mm, cy], [cx + card.width_mm, cy + card.height_mm], [cx, cy + card.height_mm]]
        cv2.fillPoly(tex, [np.round(b2tex(corners)).astype(np.int32)], (25, 25, 25))
        half = (card.pitch_mm - 3.0) / 2.0
        for (px_, py_), col in zip(card.patch_centres_board_mm(), PATCH_COLOURS):
            sq = [[px_ - half, py_ - half], [px_ + half, py_ - half], [px_ + half, py_ + half], [px_ - half, py_ + half]]
            cv2.fillPoly(tex, [np.round(b2tex(sq)).astype(np.int32)], tuple(int(c) for c in col))

    for (x, y, w, h, col) in clutter or []:
        p0 = (round((x - X0) * s), round((y - Y0) * s))
        p1 = (round((x + w - X0) * s), round((y + h - Y0) * s))
        cv2.rectangle(tex, p0, p1, tuple(int(c) for c in col), -1)
    return tex


def board_texture(board: BoardSpec, px_per_mm: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """The board alone as a texture, and its tex->board-mm transform."""
    img = board_mod.board_image(board, px_per_mm)
    pad = round(10 * px_per_mm)
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    T = np.array([[1 / px_per_mm, 0.0, -pad / px_per_mm], [0.0, 1 / px_per_mm, -pad / px_per_mm], [0.0, 0.0, 1.0]])
    return img, T


def rot(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    return cv2.Rodrigues(np.radians([rx, ry, rz]))[0]
