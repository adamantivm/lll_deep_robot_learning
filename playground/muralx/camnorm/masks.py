"""Workspace region, keep zone, clean plate and background mask for the overhead camera (canonical frame)."""

from __future__ import annotations

import cv2
import numpy as np


def polygon_to_canon(poly_mm: np.ndarray, H_base_to_canon: np.ndarray) -> np.ndarray:
    """Table-plane polygon (base frame, mm) -> canonical pixel polygon."""
    pts = np.asarray(poly_mm, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H_base_to_canon).reshape(-1, 2)


def raster(poly_px: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Filled polygon as a boolean (h, w) mask; an empty polygon gives an all-False mask."""
    w, h = size
    m = np.zeros((h, w), np.uint8)
    if len(poly_px) >= 3:
        cv2.fillPoly(m, [np.round(np.asarray(poly_px) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def clean_plate(frames: np.ndarray, arm_masks: np.ndarray, care: np.ndarray, min_free: int = 2):
    """Per-pixel median over the poses where the arm is absent.

    frames: (P, h, w, 3) uint8 canonical frames; arm_masks: (P, h, w) bool, True where the arm (dilated) is;
    care: (h, w) bool, pixels that must be covered (inside the region, outside the keep zone).
    Returns (plate uint8, free_count (h, w) int, uncovered (h, w) bool = care & free_count < min_free).
    """
    free = ~arm_masks
    count = free.sum(axis=0)
    data = np.ma.masked_array(frames.astype(np.float32), mask=np.repeat(~free[..., None], 3, axis=-1))
    med = np.ma.median(data, axis=0)
    fallback = np.median(frames.astype(np.float32), axis=0)
    plate = np.where(np.ma.getmaskarray(med), fallback, np.ma.getdata(med))
    plate = np.clip(np.round(plate), 0, 255).astype(np.uint8)
    return plate, count, care & (count < min_free)


def _disk(px: int) -> np.ndarray | None:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1)) if px > 0 else None


def background(frame: np.ndarray, plate: np.ndarray, keep: np.ndarray, threshold: float,
               open_px: int, dilate_px: int) -> np.ndarray:
    """Boolean mask of pixels to grey out: unchanged from the plate, cleaned up, never inside the keep zone."""
    diff = np.abs(frame.astype(np.int16) - plate.astype(np.int16)).max(axis=2)
    fg = (diff > threshold).astype(np.uint8)
    if (k := _disk(open_px)) is not None:
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    if (k := _disk(dilate_px)) is not None:
        fg = cv2.dilate(fg, k)
    return ~fg.astype(bool) & ~keep


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    k = _disk(px)
    return mask if k is None else cv2.dilate(mask.astype(np.uint8), k).astype(bool)
