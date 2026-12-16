"""Render a normalized copy of a raw dataset: same episodes, actions and states; camera frames through the pipeline.

The raw dataset is never modified. The copy carries ``meta/camnorm.json`` (profile id and hash, and which rig and
calibration each source came from) so training can refuse to mix profiles, and the same ids under ``camnorm`` in
``meta/info.json`` in case only info.json survives a merge.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import datasets
from .calibration import RigCalibration
from .measure import CalibrationError
from .pipeline import Pipeline
from .profile import Profile

DEFAULT_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
STAMP = "meta/camnorm.json"


def read_stamp(root: str | Path) -> dict[str, Any] | None:
    p = Path(root) / STAMP
    return json.loads(p.read_text()) if p.exists() else None


def write_stamp(root: str | Path, stamp: dict[str, Any]) -> None:
    root = Path(root)
    (root / STAMP).write_text(json.dumps(stamp, indent=1, sort_keys=True) + "\n")
    info_p = root / "meta" / "info.json"
    if info_p.exists() and "profile" in stamp:
        info = json.loads(info_p.read_text())
        info["camnorm"] = {"profile": stamp["profile"], "profile_hash": stamp["profile_hash"]}
        info_p.write_text(json.dumps(info, indent=4) + "\n")


def profile_tag(root: str | Path) -> tuple[str, str] | None:
    """(profile id, hash) a dataset was normalized with, from meta/camnorm.json or meta/info.json; None if raw."""
    s = read_stamp(root)
    if s and "profile" in s:
        return s["profile"], s["profile_hash"]
    info_p = Path(root) / "meta" / "info.json"
    if info_p.exists():
        c = json.loads(info_p.read_text()).get("camnorm")
        if c:
            return c["profile"], c["profile_hash"]
    return None


def render(raw_root: str | Path, out_root: str | Path, profile: Profile, calib: RigCalibration,
           episodes: list[int] | None = None, force: bool = False, progress=print) -> Path:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    raw_root, out_root = Path(raw_root), Path(out_root)
    calib.check_profile(profile)
    if profile_tag(raw_root):
        raise CalibrationError(f"{raw_root} is already normalized ({profile_tag(raw_root)[0]}); render raw data")
    stamp = read_stamp(raw_root) or {}
    if stamp.get("rig") and stamp["rig"] != calib.rig and not force:
        raise CalibrationError(f"{raw_root} was recorded on rig {stamp['rig']!r} but the calibration is for "
                               f"{calib.rig!r}; pass the right calibration (or force)")
    if stamp.get("calibration_hash") and stamp["calibration_hash"] != calib.hash and not force:
        raise CalibrationError(f"{raw_root} was recorded with calibration {stamp['calibration_hash']}, not "
                               f"{calib.hash}; the rig was recalibrated since. Use the calibration it was recorded "
                               "with (or force)")
    if out_root.exists():
        raise FileExistsError(f"{out_root} exists; choose a new output folder")

    src = LeRobotDataset(f"local/{raw_root.name}", root=raw_root)
    cams = [c for c in datasets.CAMERAS if datasets.video_key(c) in src.meta.features]
    size = {"top": profile.top_size, "wrist": profile.wrist_size}
    feats = {}
    for k, f in src.meta.features.items():
        if k in DEFAULT_KEYS:
            continue
        f = dict(f)
        if k.startswith("observation.images."):
            cam = k.rsplit(".", 1)[1]
            if cam not in size:
                raise CalibrationError(f"camera {cam!r} is not part of the profile (cameras: top, wrist)")
            w, h = size[cam]
            f["shape"] = (h, w, 3)
            f.pop("info", None)
        feats[k] = f
    pipe = Pipeline(profile, calib)
    dst = LeRobotDataset.create(repo_id=f"local/{out_root.name}", fps=src.meta.fps, features=feats, root=out_root,
                                robot_type=src.meta.robot_type, use_videos=True)
    task_of = {int(i): t for t, i in zip(src.meta.tasks.index, src.meta.tasks["task_index"])}
    data_keys = [k for k in feats if not k.startswith("observation.images.")]
    eps = range(src.meta.total_episodes) if episodes is None else episodes
    for e in eps:
        ep = src.meta.episodes[e]
        rows = src.hf_dataset.select(range(int(ep["dataset_from_index"]), int(ep["dataset_to_index"])))
        streams = [datasets.episode_frames(raw_root, e, c, src.meta) for c in cams]
        n = 0
        for row, frames in zip(rows, zip(*streams)):
            frame = {k: np.asarray(row[k], dtype=np.float32) if feats[k]["dtype"].startswith("float")
                     else np.asarray(row[k]) for k in data_keys}
            for c, img in zip(cams, frames):
                frame[datasets.video_key(c)] = pipe.process(img, c)
            frame["task"] = task_of[int(row["task_index"])]
            dst.add_frame(frame)
            n += 1
        if n != int(ep["length"]):
            raise RuntimeError(f"episode {e}: decoded {n} frames, expected {ep['length']}")
        dst.save_episode()
        progress(f"episode {e}: {n} frames")
    dst.finalize()
    write_stamp(out_root, {
        "profile": profile.id, "profile_hash": profile.hash,
        "steps": {k: v for k, v in profile.steps.__dict__.items()},
        "sources": [{"dataset": str(raw_root), "rig": calib.rig, "calibration_hash": calib.hash,
                     "episodes": list(eps)}],
    })
    return out_root
