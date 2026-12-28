"""Where things live: the tracked target, and the git-ignored folders the tools write to."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
OUTPUTS = REPO_ROOT / "outputs" / "robot_calibration"
DEFAULT_BOARD = HERE / "fiducial" / "charuco_5x7_35mm_letter.json"

sys.path.insert(0, str(HERE.parent / "lego_box"))
from common import Config


def setup_outputs(cfg: Config) -> Path:
    return OUTPUTS / cfg.setup


def kinematics_file(cfg: Config) -> Path:
    """The tracked result of a calibration: joint zeros and the wrist camera, next to LeRobot's file."""
    return cfg.calibration_dir / "kinematics" / f"{cfg.robot_id}.json"


def relative(path: Path) -> str:
    """A path as short as it can be printed: relative to the repo when it is inside it."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# ---- a session: everything one run of collect.py saw


class Session:
    """A folder holding one collection run: what was assumed, and one record per captured pose.

    session.json   the setup, the target (with its measured size), the image size, the LeRobot
                   calibration and the kinematics assumed while collecting
    views.jsonl    one line per pose: raw ticks, goal, currents, what each camera detected
    images/        the frames the detections came from
    monitor/       per-tick logs of position and current during the moves
    """

    def __init__(self, folder: Path, meta: dict):
        self.folder, self.meta = Path(folder), meta

    @classmethod
    def create(
        cls,
        cfg: Config,
        board_spec,
        calibration: dict,
        kinematics,
        size,
        label: str = "",
        extra: dict | None = None,
    ) -> Session:
        import json
        from dataclasses import asdict
        from datetime import datetime

        name = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else "")
        folder = setup_outputs(cfg) / name
        (folder / "images").mkdir(parents=True)
        (folder / "monitor").mkdir()
        meta = {
            "setup": cfg.setup,
            "robot_id": cfg.robot_id,
            "created": datetime.now().isoformat(timespec="seconds"),
            "board": board_spec.to_json(),
            "image_size": list(size),
            "lerobot_calibration": {m: asdict(c) for m, c in calibration.items()},
            "kinematics": kinematics.to_json(),
            **(extra or {}),
        }
        (folder / "session.json").write_text(json.dumps(meta, indent=2) + "\n")
        return cls(folder, meta)

    @classmethod
    def open(cls, folder: Path) -> Session:
        import json

        folder = Path(folder)
        if not (folder / "session.json").is_file():
            raise FileNotFoundError(f"{folder} is not a calibration session (no session.json)")
        return cls(folder, json.loads((folder / "session.json").read_text()))

    def update_meta(self, **values) -> None:
        import json

        self.meta.update(values)
        (self.folder / "session.json").write_text(json.dumps(self.meta, indent=2) + "\n")

    @property
    def board(self):
        from _board import Board, BoardSpec

        return Board(BoardSpec.from_json(self.meta["board"]))

    @property
    def size(self) -> tuple[int, int]:
        return tuple(self.meta["image_size"])

    def add_view(self, record: dict, images: dict | None = None) -> None:
        """Append one pose. Written at once, so a run that is stopped keeps what it had."""
        import json

        import cv2

        for camera, image in (images or {}).items():
            if image is not None:
                cv2.imwrite(str(self.folder / "images" / f"{record['name']}_{camera}.png"), image)
        with open(self.folder / "views.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")

    def records(self) -> list[dict]:
        import json

        path = self.folder / "views.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def views(self, skip_stages: tuple[str, ...] = ()) -> list:
        """The records as the solver wants them."""
        import numpy as np
        from _lerobot_io import ARM_JOINTS
        from _solver import View

        return [
            View(
                ticks=np.array([r["ticks"][j] for j in ARM_JOINTS], float),
                goal=np.array([r["goal"][j] for j in ARM_JOINTS], float) if r.get("goal") else None,
                detection=detection_from_json(r["wrist"]),
                name=r["name"],
            )
            for r in self.records()
            if r.get("stage") not in skip_stages
        ]


def top_detections(sessions: list[Session]) -> tuple[list, tuple[int, int] | None]:
    """What the overhead camera saw of the sheet at every pose of these sessions, and its image
    size. Sessions collected before the detections were recorded are detected again from their
    saved pictures. An empty list when there was no overhead camera."""
    import cv2
    from _board import Detector

    found, size, detector = [], None, None
    for session in sessions:
        if session.meta.get("top_image_size"):
            size = tuple(session.meta["top_image_size"])
        for record in session.records():
            top = record.get("top")
            if top is None:
                continue
            if "detection" in top:
                found.append(detection_from_json(top["detection"]))
                continue
            image = cv2.imread(str(session.folder / "images" / f"{record['name']}_top.png"))
            if image is None:
                continue
            size = size or image.shape[1::-1]
            detector = detector or Detector(session.board)
            found.append(detector.detect(image))
    return (found, size) if size else ([], None)


def detection_to_json(detection) -> dict:
    import numpy as np

    return {
        "corner_ids": np.asarray(detection.ids).astype(int).tolist(),
        "corners": np.round(detection.corners, 3).tolist(),
        "marker_ids": np.asarray(detection.marker_ids).astype(int).tolist(),
        "marker_corners": np.round(detection.marker_corners, 3).tolist(),
    }


def detection_from_json(data: dict):
    import numpy as np
    from _board import Detection

    return Detection(
        np.array(data["corner_ids"], int),
        np.array(data["corners"], float).reshape(-1, 2),
        np.array(data["marker_ids"], int),
        np.array(data["marker_corners"], float).reshape(-1, 4, 2),
    )


def latest_session(cfg: Config) -> Path | None:
    folders = sorted(p.parent for p in setup_outputs(cfg).glob("*/session.json"))
    return folders[-1] if folders else None
