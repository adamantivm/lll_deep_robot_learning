"""A tiny raw LeRobot dataset recorded from a simulated rig (the arm sweeping over the table)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from camnorm import robot_model as rm

from .sim_scene import SIZE, START_Q, SimRig

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def features(size=SIZE) -> dict:
    w, h = size
    names = [f"{j}.pos" for j in JOINTS]
    img = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}
    return {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "action": {"dtype": "float32", "shape": (6,), "names": names},
        "observation.images.top": dict(img),
        "observation.images.wrist": dict(img),
    }


def trajectory(n: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    goal = START_Q + np.array([rng.uniform(-0.8, 0.8), 1.2, -1.0, 1.6, 0.0, 0.5])
    return [START_Q + (goal - START_Q) * (0.5 - 0.5 * np.cos(np.pi * i / (n - 1))) for i in range(n)]


def record(rig: SimRig, root: Path, episodes: int = 2, frames: int = 16, fps: int = 30) -> Path:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    jm = rm.JointMap()
    ds = LeRobotDataset.create(repo_id=f"local/{Path(root).name}", fps=fps, features=features(), root=root,
                               robot_type="so101_follower", use_videos=True)
    for e in range(episodes):
        qs = trajectory(frames, seed=e)
        for i, q in enumerate(qs):
            state = np.array(list(jm.from_qpos(q).values()), np.float32)
            nxt = np.array(list(jm.from_qpos(qs[min(i + 1, len(qs) - 1)]).values()), np.float32)
            ds.add_frame({"observation.state": state, "action": nxt, "observation.images.top": rig.top(q),
                          "observation.images.wrist": rig.wrist(q), "task": "sweep over the table"})
        ds.save_episode()
    ds.finalize()
    return Path(root)
