"""The per-frame chain: raw RGB frame -> canonical RGB frame, from a profile and a rig calibration.

Everything expensive (remap tables, masks, the colour matrix, the plate) is prepared once at construction. ``process``
is pure: the same frame always gives byte-identical output.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import colour, geometry, masks

STAGES = ("geometry", "colour", "region", "background")


class Pipeline:
    def __init__(self, profile, calib, plate: np.ndarray | None = None) -> None:
        self.profile, self.calib = profile, calib
        s = profile.steps
        self.steps = s
        self.size = {"top": tuple(profile.top_size), "wrist": tuple(profile.wrist_size)}
        mx, my, _ = geometry.top_map(calib.H_top, calib.intr("top"), self.size["top"])
        wx, wy, _ = geometry.wrist_map(calib.R_wrist, profile.K_wrist, calib.intr("wrist"), self.size["wrist"])
        self.float_maps = {"top": (mx, my), "wrist": (wx, wy)}  # canonical px -> raw px (for drawing)
        self._maps = {"top": geometry.fixed_point_maps(mx, my), "wrist": geometry.fixed_point_maps(wx, wy)}
        self._colour = {"top": np.asarray(calib.colour_top, np.float32),
                        "wrist": np.asarray(calib.colour_wrist, np.float32)}
        H = profile.H_base_to_canon
        self.region = masks.raster(masks.polygon_to_canon(profile.region_mm, H), self.size["top"]) \
            if len(profile.region_mm) >= 3 else np.ones(self.size["top"][::-1], bool)
        self.keep = masks.raster(masks.polygon_to_canon(profile.keep_mm, H), self.size["top"])
        self.plate = plate if plate is not None else calib.load_plate()

    def process(self, frame: np.ndarray, camera: str, upto: str = "background") -> np.ndarray:
        """Normalize one RGB uint8 frame from ``camera`` ("top" or "wrist"), running stages up to ``upto``."""
        return self.stages(frame, camera, upto)[-1][1]

    def stages(self, frame: np.ndarray, camera: str, upto: str = "background",
               with_masks: bool = False) -> list[tuple[str, np.ndarray]] | tuple[list, dict]:
        """Every stage's output, in order: [("geometry", img), ("colour", img), ...]. Disabled stages are skipped
        (their input passes through). With ``with_masks`` also returns {"region": bool, "background": bool} masks of
        the pixels each mask stage greyed (top camera only)."""
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected an RGB uint8 (h, w, 3) frame, got {frame.dtype} {frame.shape}")
        last = STAGES.index(upto)
        s = self.steps
        out_stages: list[tuple[str, np.ndarray]] = []
        grey_masks: dict[str, np.ndarray] = {}
        if s.geometry:
            m1, m2 = self._maps[camera]
            out = cv2.remap(frame, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out_stages.append(("geometry", out))
        else:
            out = cv2.resize(frame, self.size[camera], interpolation=cv2.INTER_AREA)
            out_stages.append(("resize (geometry off)", out))
        if last >= 1 and s.colour:
            out = colour.apply(out, self._colour[camera], linear=s.colour_linear)
            out_stages.append(("colour", out))
        if camera == "top" and last >= 2:
            # Both masks are computed on the colour-corrected image (the plate is stored in that same space).
            coloured = out
            if s.region_mask:
                grey_masks["region"] = ~self.region
                out = out.copy()
                out[grey_masks["region"]] = s.grey
                out_stages.append(("region", out))
            if last >= 3 and s.background_mask and self.plate is not None:
                bg = masks.background(coloured, self.plate, self.keep, s.background_threshold,
                                      s.background_open_px, s.background_dilate_px)
                grey_masks["background"] = bg & ~grey_masks.get("region", np.zeros_like(bg))
                out = out.copy()
                out[bg] = s.grey
                out_stages.append(("background", out))
        return (out_stages, grey_masks) if with_masks else out_stages
