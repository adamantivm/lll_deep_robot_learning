"""Recording files: recordings/<dataset name>.toml, one per recorded dataset, kept in git.

They hold what the dataset itself can't: notes about the session, which episodes are bad and why, and
the commit id (revision) of the version on the Hub. record.py creates the file, you write the notes
and bad episodes, and push_dataset.py fills in the revision.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from so101_common import REPO_ROOT, ConfigError

RECORDINGS = REPO_ROOT / "recordings"
KEYS = {"dataset", "task", "setup", "revision", "notes", "bad_episodes"}

TEMPLATE = """\
dataset = "{dataset}"
task = "{task}"
setup = "{setup}"
revision = ""  # commit id on the Hub, written by push_dataset.py
notes = ""

[bad_episodes]  # episode number = "why", e.g.  3 = "dropped the block"
"""


@dataclass
class Recording:
    path: Path
    dataset: str
    revision: str
    notes: str
    bad_episodes: dict[int, str]

    def card_text(self) -> str:
        """The notes and bad episodes, as the description on the dataset's Hub page."""
        parts = [self.notes.strip()] if self.notes.strip() else []
        if self.bad_episodes:
            lines = [f"- {n}: {why}" for n, why in sorted(self.bad_episodes.items())]
            parts.append("Bad episodes, to exclude when training:\n\n" + "\n".join(lines))
        return "\n\n".join(parts)


def recording_path(repo_id: str) -> Path:
    return RECORDINGS / f"{repo_id.split('/')[-1]}.toml"


def create_recording(repo_id: str, task: str, setup: str) -> Path:
    """Create the file for a dataset, unless it's already there."""
    path = recording_path(repo_id)
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_text(TEMPLATE.format(dataset=repo_id, task=task, setup=setup))
    return path


def load_recording(path: Path) -> Recording:
    try:
        raw = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    if unknown := set(raw) - KEYS:
        raise ConfigError(f"{path}: unknown keys {sorted(unknown)}; allowed: {sorted(KEYS)}")
    if not raw.get("dataset"):
        raise ConfigError(f"{path}: missing dataset")
    try:
        bad = {int(n): str(why) for n, why in raw.get("bad_episodes", {}).items()}
    except ValueError as e:
        raise ConfigError(f"{path}: [bad_episodes] keys must be episode numbers ({e})") from e
    return Recording(path, raw["dataset"], raw.get("revision", ""), raw.get("notes", ""), bad)


def set_revision(path: Path, revision: str) -> None:
    """Write the revision, leaving the rest of the file (comments too) as it is."""
    text, n = re.subn(
        r'^revision = "[^"]*"', f'revision = "{revision}"', path.read_text(), flags=re.MULTILINE
    )
    if n != 1:
        raise ConfigError(f'{path}: expected one line like: revision = "..."')
    path.write_text(text)
