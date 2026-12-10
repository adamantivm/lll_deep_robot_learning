"""Shared settings and personal-config loading for the Lego box experiment (see PLAN.md)."""

from __future__ import annotations

import argparse
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = REPO_ROOT / "outputs" / "lego_box"

# Fixed for everyone, so that every dataset can be merged with every other one.
# Changing any of these makes new datasets incompatible with the old ones.
FPS = 30
WIDTH, HEIGHT = 640, 480
CAMERA_NAMES = ("top", "wrist")
TASK = "Pick up the Lego block and put it in the box"
USE_DEGREES = True  # LeRobot 0.7 default; pinned so it can never silently change
FOURCC = "MJPG"  # two 640x480 streams at 30 fps fit on one USB 2 bus only when compressed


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
    cameras: dict[str, str]
    hf_user: str

    @property
    def calibration_file(self) -> Path:
        return self.calibration_dir / "robots" / "so_follower" / f"{self.robot_id}.json"

    @property
    def leader_calibration_file(self) -> Path | None:
        if self.leader_calibration_dir is None or self.leader_id is None:
            return None
        return self.leader_calibration_dir / "teleoperators" / "so_leader" / f"{self.leader_id}.json"


def _repo_path(value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(value).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"{path} not found. Copy shared/lego_box/config.example.toml to start one.")
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e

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

    cameras = {name: need("cameras", name) for name in CAMERA_NAMES}
    extra = set(raw.get("cameras", {})) - set(CAMERA_NAMES)
    if extra:
        raise ConfigError(f"{path}: unknown cameras {sorted(extra)}; the names are fixed: {CAMERA_NAMES}")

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
        hf_user=need("hub", "user"),
    )


def camera_configs(cfg: Config) -> dict:
    """LeRobot camera configs for the fixed names, resolution and fps."""
    from lerobot.cameras.opencv import OpenCVCameraConfig

    return {
        name: OpenCVCameraConfig(
            index_or_path=Path(device), fps=FPS, width=WIDTH, height=HEIGHT, fourcc=FOURCC
        )
        for name, device in cfg.cameras.items()
    }


def config_arg_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config", required=True, help="your personal config, e.g. playground/<you>/lego_box.toml"
    )
    return parser
