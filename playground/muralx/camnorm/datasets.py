"""Reading raw frames out of a local LeRobot (v3) dataset, decoded exactly as training would see them."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

CAMERAS = ("top", "wrist")


def video_key(camera: str) -> str:
    return f"observation.images.{camera}"


def metadata(root: str | Path):
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    root = Path(root)
    return LeRobotDatasetMetadata(repo_id=f"local/{root.name}", root=root)


def episode_frames(root: str | Path, episode: int, camera: str, meta=None) -> Iterator[np.ndarray]:
    """RGB uint8 frames of one episode's camera stream, in order."""
    import av

    meta = meta or metadata(root)
    key = video_key(camera)
    if meta.episodes is None:
        from lerobot.datasets.utils import load_episodes

        meta.episodes = load_episodes(meta.root)
    ep = meta.episodes[episode]
    t0, t1 = float(ep[f"videos/{key}/from_timestamp"]), float(ep[f"videos/{key}/to_timestamp"])
    path = Path(meta.root) / meta.get_video_file_path(episode, key)
    half = 0.5 / meta.fps
    with av.open(str(path)) as c:
        stream = c.streams.video[0]
        c.seek(int(max(0.0, t0 - 1.0) / stream.time_base), stream=stream, backward=True)
        for fr in c.decode(stream):
            t = float(fr.pts * stream.time_base)
            if t < t0 - half:
                continue
            if t >= t1 - half:
                break
            yield fr.to_ndarray(format="rgb24")
