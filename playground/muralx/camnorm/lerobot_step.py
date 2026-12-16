"""The camnorm LeRobot processor step: raw camera frames -> the profile's canonical frames, inside a checkpoint.

A checkpoint trained on normalized data carries this step first in its preprocessor (``train.py`` puts it there). The
profile travels inside the step config, so the checkpoint says which canonical view it expects. The rig's calibration
does not (it differs per rig): it comes from the ``calibration`` override or the ``CAMNORM_CALIBRATION`` environment
variable, and is checked against the embedded profile before the first frame.

The checkpoint stores the step by class path (``camnorm.lerobot_step.CamnormStep``), so LeRobot imports it on load as
long as ``playground/muralx`` is on PYTHONPATH (``python -m camnorm record-policy`` sets that up).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.processor.pipeline import ObservationProcessorStep, ProcessorStepRegistry

ENV = "CAMNORM_CALIBRATION"
CLASS_PATH = "camnorm.lerobot_step.CamnormStep"


@ProcessorStepRegistry.register("camnorm")
@dataclass
class CamnormStep(ObservationProcessorStep):
    profile: dict[str, Any] = field(default_factory=dict)  # Profile.to_json()
    calibration: str | None = None  # path to the rig calibration json (else $CAMNORM_CALIBRATION)
    cameras: tuple[str, ...] = ("top", "wrist")

    def __post_init__(self) -> None:
        self._pipe = None

    # -- setup ------------------------------------------------------------------------------------------------
    def _pipeline(self):
        if self._pipe is None:
            from .calibration import RigCalibration
            from .pipeline import Pipeline
            from .profile import Profile

            path = self.calibration or os.environ.get(ENV)
            if not path:
                raise RuntimeError(f"camnorm: no rig calibration. This policy expects the {self.profile.get('name')}"
                                   f"_v{self.profile.get('version')} view; set {ENV}=<your rig calibration .json> "
                                   "or pass the processor override {'camnorm': {'calibration': ...}}")
            prof = Profile.from_json(self.profile)
            calib = RigCalibration.load(path)
            calib.check_profile(prof)
            self._pipe = Pipeline(prof, calib)
        return self._pipe

    # -- processing -------------------------------------------------------------------------------------------
    def observation(self, observation: dict) -> dict:
        pipe = None
        out = dict(observation)
        for cam in self.cameras:
            key = f"observation.images.{cam}"
            if key not in observation:
                continue
            pipe = pipe or self._pipeline()
            out[key] = _apply(observation[key], lambda img, c=cam: pipe.process(img, c))
        return out

    def get_config(self) -> dict[str, Any]:
        return {"profile": self.profile, "calibration": None, "cameras": list(self.cameras)}

    def transform_features(self, features):
        obs = features.get(PipelineFeatureType.OBSERVATION, {})
        size = {"top": self.profile["top_size"], "wrist": self.profile["wrist_size"]}
        for cam in self.cameras:
            key = f"observation.images.{cam}"
            if key in obs:
                w, h = size[cam]
                obs[key] = PolicyFeature(type=obs[key].type, shape=(3, h, w))
        return features


def _apply(x, fn):
    """Run fn (RGB uint8 HWC -> RGB uint8 HWC) on an image in any LeRobot layout, returning the same layout.

    Accepts torch or numpy; float in [0, 1] or uint8; CHW, BCHW, HWC or BHWC; any device.
    """
    is_torch = isinstance(x, torch.Tensor)
    arr = x.detach().cpu().numpy() if is_torch else np.asarray(x)
    batched = arr.ndim == 4
    if not batched:
        arr = arr[None]
    chw = arr.shape[1] == 3 and arr.shape[-1] != 3
    hwc = arr.transpose(0, 2, 3, 1) if chw else arr
    is_float = np.issubdtype(hwc.dtype, np.floating)
    u8 = np.clip(np.round(hwc * 255.0), 0, 255).astype(np.uint8) if is_float else hwc.astype(np.uint8)
    res = np.stack([fn(np.ascontiguousarray(im)) for im in u8])
    res = res.astype(np.float32) / 255.0 if is_float else res
    if chw:
        res = res.transpose(0, 3, 1, 2)
    if not batched:
        res = res[0]
    res = np.ascontiguousarray(res)
    if is_torch:
        return torch.from_numpy(res).to(device=x.device, dtype=x.dtype if is_float else torch.uint8)
    return res
