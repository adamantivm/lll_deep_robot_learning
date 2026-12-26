"""What every SO-101 script shares: fixed settings, and loading setups (setups/) and tasks (tasks/)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUPS = REPO_ROOT / "setups"
TASKS = REPO_ROOT / "tasks"
OUTPUTS = REPO_ROOT / "outputs" / "so101"
# On macOS there is no /dev/v4l/by-id: cameras are named by their AVFoundation unique ID instead.
MAC = sys.platform == "darwin"

# Fixed for everyone and every task, so that every dataset can be merged with every other one.
# Changing any of these makes new datasets incompatible with the old ones.
FPS = 30
WIDTH, HEIGHT = 640, 480
CAMERA_NAMES = ("top", "wrist")
USE_DEGREES = True  # LeRobot 0.7 default; pinned so it can never silently change
# Rest pose, agreed by the team: fully folded, wrist pointing up, gripper open. Every episode starts
# and ends here. Follower degrees (USE_DEGREES); gripper 0 = closed, 100 = open. The folded joints sit
# 5° short of the hard stops measured on julian_desk, so the servos don't push against them at rest.
REST_POSE = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -103.0,
    "elbow_flex.pos": 92.0,
    "wrist_flex.pos": -105.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": 100.0,
}
REST_TOLERANCE = (
    10.0  # an episode start/end farther than this from REST_POSE (any joint) is flagged
)
# Optional VR "unpark" (record.py --unpark): when B starts an episode, the arm ramps from REST_POSE to
# here (recorded), so teleop starts with the gripper pointing down instead of unfolding the wrist by
# hand. Measured on julian_desk, centered and rounded. Gripper open, like rest.
UNPARK_POSE = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -72.0,
    "elbow_flex.pos": 73.0,
    "wrist_flex.pos": 81.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": 100.0,
}
# Default USB video format. Not part of the dataset (frames are stored decoded), so a camera can
# override it in the personal config, e.g. a Logitech C270 whose MJPG stream is corrupt.
DEFAULT_FOURCC = "MJPG"


class ConfigError(Exception):
    pass


@dataclass
class Config:
    path: Path
    setup: str
    notes: str
    robot_port: str
    robot_id: str
    calibration_dir: Path
    teleop: str  # "vr" or "leader"
    vr_config: Path | None
    leader_port: str | None
    leader_id: str | None
    leader_calibration_dir: Path | None
    cameras: dict[str, str]  # name -> device path (Linux) or unique ID (macOS)
    camera_fourcc: dict[str, str]  # name -> USB video format (Linux only)
    hf_user: str

    @property
    def calibration_file(self) -> Path:
        return self.calibration_dir / "robots" / "so_follower" / f"{self.robot_id}.json"

    @property
    def leader_calibration_file(self) -> Path | None:
        if self.leader_calibration_dir is None or self.leader_id is None:
            return None
        return (
            self.leader_calibration_dir / "teleoperators" / "so_leader" / f"{self.leader_id}.json"
        )


# Every key a setup.toml may have, to catch misspelled ones.
SETUP_KEYS = {
    "setup": {"name", "notes"},
    "robot": {"port", "id", "calibration_dir"},
    "teleop": {"type", "vr_config", "leader_port", "leader_id", "leader_calibration_dir"},
    "cameras": set(CAMERA_NAMES),
    "hub": {"user"},
}


def unknown_setup_keys(raw: dict) -> list[str]:
    """Sections and keys of a parsed setup.toml that no script reads, e.g. ["[robot] prot"]."""
    unknown = []
    for section, values in raw.items():
        if section not in SETUP_KEYS:
            unknown.append(f"[{section}]" if isinstance(values, dict) else section)
        elif isinstance(values, dict):
            unknown += [f"[{section}] {key}" for key in values if key not in SETUP_KEYS[section]]
    return unknown


@dataclass
class Task:
    name: str  # the file name; dataset names start with it
    instruction: str
    trial_scores: list[str]


def load_task(name: str) -> Task:
    """tasks/<name>.toml, e.g. load_task("lego_box")."""
    path = TASKS / f"{name}.toml"
    if not re.fullmatch(r"[A-Za-z0-9_]+", name) or not path.is_file():
        known = ", ".join(sorted(p.stem for p in TASKS.glob("*.toml"))) or "none"
        raise ConfigError(f"no task {name!r} in {TASKS} (tasks: {known})")
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    if unknown := set(raw) - {"instruction", "trial_scores"}:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}")
    if not raw.get("instruction"):
        raise ConfigError(f"{path}: missing instruction")
    return Task(name, raw["instruction"], raw.get("trial_scores", []))


def _repo_path(value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def setup_path(setup: str | Path) -> Path:
    """A setup name (`julian_desk` -> setups/julian_desk/setup.toml), or a path to a setup TOML."""
    setup = Path(setup)
    return setup if setup.suffix == ".toml" else SETUPS / setup / "setup.toml"


def load_config(setup: str | Path) -> Config:
    path = setup_path(setup)
    if not path.is_file():
        raise ConfigError(f"{path} not found. Copy setups/setup.example.toml to start one.")
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    # A warning, not an error: an extra key doesn't change what the scripts do.
    unknown = [key for key in unknown_setup_keys(raw) if not key.startswith("[cameras]")]
    if unknown:
        print(
            f"warning: {path}: unknown {', '.join(unknown)} (misspelled?); ignored", file=sys.stderr
        )

    def need(section: str, key: str) -> str:
        value = raw.get(section, {}).get(key)
        if not value:
            raise ConfigError(f"{path}: missing [{section}] {key}")
        return str(value)

    setup = need("setup", "name")
    if not re.fullmatch(r"[A-Za-z0-9_]+", setup):
        raise ConfigError(f"{path}: [setup] name may only use letters, digits and underscores")

    teleop = raw.get("teleop", {})
    teleop_type = need("teleop", "type")
    if teleop_type not in ("vr", "leader"):
        raise ConfigError(f'{path}: [teleop] type must be "vr" or "leader", not {teleop_type!r}')
    if teleop_type == "vr":
        need("teleop", "vr_config")
    else:
        for key in ("leader_port", "leader_id", "leader_calibration_dir"):
            need("teleop", key)

    raw_cameras = raw.get("cameras", {})
    extra = set(raw_cameras) - set(CAMERA_NAMES)
    if extra:
        raise ConfigError(
            f"{path}: unknown cameras {sorted(extra)}; the names are fixed: {CAMERA_NAMES}"
        )
    cameras, camera_fourcc = {}, {}
    for name in CAMERA_NAMES:
        entry = raw_cameras.get(name)
        if isinstance(entry, str):  # top = "/dev/v4l/by-id/..."
            entry = {"device": entry}
        if not isinstance(entry, dict) or not entry.get("device"):
            raise ConfigError(
                f'{path}: missing [cameras] {name} (a device path, on macOS a unique ID, or {{ device = "...", fourcc = "YUYV" }})'
            )
        cameras[name] = str(entry["device"])
        camera_fourcc[name] = str(entry.get("fourcc", DEFAULT_FOURCC)).upper()

    return Config(
        path=path,
        setup=setup,
        notes=raw.get("setup", {}).get("notes", ""),
        robot_port=need("robot", "port"),
        robot_id=need("robot", "id"),
        calibration_dir=_repo_path(need("robot", "calibration_dir")),
        teleop=teleop_type,
        vr_config=_repo_path(teleop.get("vr_config")),
        leader_port=teleop.get("leader_port"),
        leader_id=teleop.get("leader_id"),
        leader_calibration_dir=_repo_path(teleop.get("leader_calibration_dir")),
        cameras=cameras,
        camera_fourcc=camera_fourcc,
        hf_user=need("hub", "user"),
    )


# Lists the cameras in the order OpenCV's macOS backend numbers them (OpenCV 4.13,
# cap_avfoundation_mac.mm): AVFoundation's video ("vide") and muxed ("muxx") devices, sorted by
# uniqueID with NSString compare:, then OpenCV opens devices[index]. JavaScript for Automation
# reaches AVFoundation without adding pyobjc as a dependency.
_LIST_MAC_CAMERAS_JS = """
$.NSBundle.bundleWithPath("/System/Library/Frameworks/AVFoundation.framework").load;
const C = $.NSClassFromString("AVCaptureDevice");
const devices = C.devicesWithMediaType("vide").arrayByAddingObjectsFromArray(C.devicesWithMediaType("muxx"));
const names = {};
for (const d of devices.js) names[d.uniqueID.js] = d.localizedName.js;
const ids = devices.valueForKey("uniqueID").sortedArrayUsingSelector("compare:").js.map(s => s.js);
JSON.stringify(ids.map(id => [id, names[id]]));
"""


def mac_cameras() -> list[tuple[str, str]]:
    """(unique ID, name) of every camera on this Mac. A camera's OpenCV index is its position."""
    try:
        out = subprocess.run(
            ["osascript", "-l", "JavaScript", "-e", _LIST_MAC_CAMERAS_JS],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise ConfigError(f"could not list the cameras: {getattr(e, 'stderr', None) or e}") from e
    return [(uid, name) for uid, name in json.loads(out)]


def mac_camera_index(unique_id: str) -> int:
    cameras = mac_cameras()
    ids = [uid for uid, _ in cameras]
    if unique_id in ids:
        return ids.index(unique_id)
    found = "; ".join(f'"{uid}" ({name})' for uid, name in cameras) or "none"
    raise ConfigError(
        f"no camera with unique ID {unique_id!r} (plugged in?). Cameras on this Mac: {found}"
    )


def camera_config(cfg: Config, name: str):
    """LeRobot camera config for one camera, with the fixed resolution and fps.

    Linux: the device path, forcing OpenCV's V4L2 backend (LeRobot's default lets OpenCV pick one,
    which made a Logitech C270 miss LeRobot's 1 s warmup) and the configured USB format.
    macOS: the unique ID, turned into the index OpenCV's AVFoundation backend opens. Raises
    ConfigError if no camera has that ID. macOS chooses the USB format itself.
    Both allow 2 s of warmup for cameras that are slow to start.
    """
    from lerobot.cameras.configs import Cv2Backends
    from lerobot.cameras.opencv import OpenCVCameraConfig

    device = cfg.cameras[name]
    if MAC:
        index_or_path, backend, fourcc = mac_camera_index(device), Cv2Backends.AVFOUNDATION, None
    else:
        index_or_path, backend, fourcc = Path(device), Cv2Backends.V4L2, cfg.camera_fourcc[name]
    return OpenCVCameraConfig(
        index_or_path=index_or_path,
        fps=FPS,
        width=WIDTH,
        height=HEIGHT,
        fourcc=fourcc,
        backend=backend,
        warmup_s=2,
    )


def camera_configs(cfg: Config) -> dict:
    """LeRobot camera configs for all the cameras (see camera_config)."""
    return {name: camera_config(cfg, name) for name in cfg.cameras}


def rest_offsets(pose: dict[str, float]) -> list[str]:
    """Joints farther than REST_TOLERANCE from REST_POSE, e.g. ["elbow_flex +14"]."""
    return [
        f"{name.removesuffix('.pos')} {pose[name] - rest:+.0f}"
        for name, rest in REST_POSE.items()
        if name in pose and abs(pose[name] - rest) > REST_TOLERANCE
    ]


def repo_id_for(cfg: Config, task: str, session: str) -> str:
    """Hub repo id of one recording session: <hub user>/<task>_<setup>_<session>."""
    return f"{cfg.hf_user}/{task}_{cfg.setup}_{session}"


def dataset_root(repo_id: str) -> Path:
    """Local folder LeRobot reads and writes a dataset in (the Hugging Face cache by default)."""
    base = os.environ.get("HF_LEROBOT_HOME") or Path.home() / ".cache" / "huggingface" / "lerobot"
    return Path(base) / repo_id


SETUP_HELP = "your setup: a folder name in setups/ (e.g. julian_desk), or a path to its setup.toml"
TASK_HELP = "the task: a file name in tasks/, without .toml (e.g. lego_box)"


def config_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--setup", required=True, help=SETUP_HELP)
    return parser
