"""Fixed colour correction from a colour card: one 3x4 affine matrix per camera, fitted once at calibration."""

from __future__ import annotations

import cv2
import numpy as np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """sRGB 0-255 -> linear 0-1."""
    c = np.asarray(x, dtype=np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """linear 0-1 -> sRGB 0-255 (float)."""
    c = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    return (np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255.0).astype(np.float32)


_DECODE_LUT = srgb_to_linear(np.arange(256))


def sample_patches(img: np.ndarray, centres_px: np.ndarray, half_px: int) -> np.ndarray:
    """Mean RGB in a (2*half+1)^2 square around each centre. Returns (N, 3) float; NaN rows for off-image patches."""
    h, w = img.shape[:2]
    out = np.full((len(centres_px), 3), np.nan)
    for i, (x, y) in enumerate(np.round(centres_px).astype(int)):
        if half_px <= x < w - half_px and half_px <= y < h - half_px:
            out[i] = img[y - half_px:y + half_px + 1, x - half_px:x + half_px + 1].reshape(-1, 3).mean(axis=0)
    return out


def fit(src_rgb: np.ndarray, dst_rgb: np.ndarray, linear: bool = False) -> np.ndarray:
    """Least-squares 3x4 matrix M with dst ~= M @ [src, 1]. Inputs are 0-255 patch colours, (N, 3)."""
    ok = ~(np.isnan(src_rgb).any(axis=1) | np.isnan(dst_rgb).any(axis=1))
    if ok.sum() < 6:
        raise ValueError(f"colour fit needs at least 6 visible patches, got {int(ok.sum())}")
    s, d = src_rgb[ok].astype(np.float64), dst_rgb[ok].astype(np.float64)
    if linear:
        s, d = srgb_to_linear(s).astype(np.float64), srgb_to_linear(d).astype(np.float64)
    A = np.c_[s, np.ones(len(s))]
    X, *_ = np.linalg.lstsq(A, d, rcond=None)  # 4 x 3
    return X.T.astype(np.float32)  # 3 x 4


def apply_to_colours(rgb: np.ndarray, M: np.ndarray, linear: bool = False) -> np.ndarray:
    """Apply M to (N, 3) colours (0-255), returning 0-255 floats (for error reporting)."""
    x = srgb_to_linear(rgb) if linear else np.asarray(rgb, dtype=np.float32)
    y = x @ M[:, :3].T + M[:, 3]
    return linear_to_srgb(y) if linear else np.clip(y, 0, 255)


def apply(img: np.ndarray, M: np.ndarray, linear: bool = False) -> np.ndarray:
    """Apply M to an RGB uint8 image. Deterministic; output uint8."""
    if linear:
        y = cv2.transform(_DECODE_LUT[img], M)
        return np.round(linear_to_srgb(y)).astype(np.uint8)
    y = cv2.transform(img.astype(np.float32), M)
    return np.clip(np.round(y), 0, 255).astype(np.uint8)


def mean_error(corrected: np.ndarray, target: np.ndarray) -> float:
    ok = ~(np.isnan(corrected).any(axis=1) | np.isnan(target).any(axis=1))
    return float(np.abs(corrected[ok] - target[ok]).mean())
