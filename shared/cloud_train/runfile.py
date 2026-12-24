"""Run files: one TOML file per training run, shared by every launcher (see DESIGN.md).

    [run]                                   # launcher settings
    name = "act_lego_box_smoke2"            # model repo <hub_org>/<name>, Trackio run name
    gpu = "L40S"                            # optional, see GPU_DEFAULT …
    [train]                                 # passed to lerobot-train: a.b = 1 → --a.b=1
    dataset.repo_id = "lazy-learners-lair/lego_box_julian_desk_smoke2"
    policy.type = "act"                     # train from scratch, or instead:
    # policy.path = "lerobot/smolvla_base"  # fine-tune a pretrained model (Hub repo or local dir)
    steps = 50000

The launcher owns the output directory, the model repo and Trackio, so those can't be set in [train].
"""

from __future__ import annotations

import json
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

GPU_DEFAULT = "L40S"
CPU_DEFAULT = 8
MEMORY_GB_DEFAULT = 32
TIMEOUT_H_DEFAULT = 6
HUB_ORG_DEFAULT = "lazy-learners-lair"
# Public static dashboard, one per person ({user}: the HF user of the token); see DESIGN.md.
TRACKIO_SPACE_DEFAULT = "lazy-learners-lair/trackio-{user}"
TRACKIO_PROJECT = "lerobot"

RUN_KEYS = {"name", "gpu", "cpu", "memory_gb", "timeout_h", "hub_org", "private", "trackio_space"}
OWNED_BY_LAUNCHER = (
    "output_dir",
    "job_name",
    "policy.repo_id",
    "policy.push_to_hub",
    "policy.private",
    "trackio.",
    "job.",
)
REQUIRED_TRAIN = ("dataset.repo_id",)
POLICY_KEYS = ("policy.type", "policy.path")  # exactly one: from scratch, or fine-tune
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")

# --probe: log often, never save, push or track; the launcher stops it after a few log lines.
PROBE_OVERRIDES = {
    "log_freq": 25,
    "save_freq": 10**9,
    "policy.push_to_hub": False,
    "trackio.enable": False,
}


class RunFileError(ValueError):
    pass


@dataclass
class Run:
    path: Path
    text: str  # the run file as written, uploaded next to the model
    name: str
    gpu: str = GPU_DEFAULT
    cpu: int = CPU_DEFAULT
    memory_gb: int = MEMORY_GB_DEFAULT
    timeout_h: float = TIMEOUT_H_DEFAULT
    hub_org: str = HUB_ORG_DEFAULT
    private: bool = True
    trackio_space: str = TRACKIO_SPACE_DEFAULT  # "" turns tracking off
    train: dict[str, object] = field(default_factory=dict)

    @property
    def model_repo(self) -> str:
        return f"{self.hub_org}/{self.name}"

    @property
    def policy(self) -> str:
        """What is trained, for logs: the policy type, or the pretrained model it starts from."""
        if "policy.path" in self.train:
            return f"fine-tune of {self.train['policy.path']}"
        return str(self.train["policy.type"])

    @property
    def steps(self) -> int:
        return int(self.train.get("steps", 100_000))  # lerobot-train's default

    def lerobot_args(self, probe: bool = False) -> list[str]:
        """lerobot-train arguments, except --output_dir (the launcher picks it on the machine)."""
        options: dict[str, object] = {
            "job_name": self.name,
            "policy.device": "cuda",
            "num_workers": self.cpu,
            "policy.repo_id": self.model_repo,
            "policy.push_to_hub": True,
            "policy.private": self.private,
            # Logged locally in the container; the launcher serves and publishes it.
            "trackio.enable": bool(self.trackio_space),
            "trackio.project": TRACKIO_PROJECT,
        }
        options.update(self.train)
        if probe:
            options.update(PROBE_OVERRIDES)
        return [f"--{key}={_format(value)}" for key, value in options.items()]


def load_run(path: str | Path) -> Run:
    path = Path(path)
    text = path.read_text()
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise RunFileError(f"{path}: {exc}") from exc

    run = data.get("run", {})
    unknown = set(run) - RUN_KEYS
    if unknown:
        raise RunFileError(
            f"{path}: unknown [run] keys {sorted(unknown)}; allowed: {sorted(RUN_KEYS)}"
        )
    name = run.get("name") or path.stem
    if not NAME_RE.match(name):
        raise RunFileError(f"{path}: run name {name!r}: use letters, digits, '_', '-', '.'")

    train = _flatten(data.get("train", {}))
    for key in train:
        if any(
            key == owned or (owned.endswith(".") and key.startswith(owned))
            for owned in OWNED_BY_LAUNCHER
        ):
            raise RunFileError(f"{path}: [train] {key} is set by the launcher, remove it")
    missing = [key for key in REQUIRED_TRAIN if key not in train]
    if missing:
        raise RunFileError(f"{path}: [train] needs {missing}")
    policy_keys = [key for key in POLICY_KEYS if key in train]
    if len(policy_keys) != 1:
        raise RunFileError(
            f"{path}: [train] needs exactly one of policy.type (train from scratch) "
            f"or policy.path (fine-tune a pretrained model), found {policy_keys or 'neither'}"
        )
    extra = set(data) - {"run", "train"}
    if extra:
        raise RunFileError(f"{path}: unknown sections {sorted(extra)}; use [run] and [train]")

    return Run(
        path=path,
        text=text,
        name=name,
        train=train,
        **{key: run[key] for key in RUN_KEYS - {"name"} if key in run},
    )


def _flatten(table: dict, prefix: str = "") -> dict[str, object]:
    flat: dict[str, object] = {}
    for key, value in table.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _format(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return json.dumps(value)
    return str(value)
