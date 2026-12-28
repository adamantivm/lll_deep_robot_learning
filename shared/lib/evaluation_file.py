"""Evaluation files: evaluations/<model name>.toml, one per model, kept in git.

One [[evaluation]] section per variation (stock, another block color, ...), with one
[[evaluation.trials]] block per trial. run_eval.py adds sections and trials at the end of the file and
never changes what is already there, so you can edit it by hand at any time. push_eval.py fills in the
rollout_revision.
"""

from __future__ import annotations

import datetime
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from common import REPO_ROOT, ConfigError

EVALUATIONS = REPO_ROOT / "evaluations"

FILE_TEMPLATE = """\
# How {name} scored on the arm. One [[evaluation]] section per variation.
# score = how far the trial got, from worst to best: {scores}

policy = {policy}
revision = {revision}  # the model's commit id on the Hub
"""

SECTION_TEMPLATE = """
[[evaluation]]
variation = {variation}
date = {date}
setup = {setup}
rollout = {rollout}  # the recorded trials, a dataset on the Hub
rollout_revision = ""  # its commit id, written by push_eval.py
duration_s = {duration_s:g}
n_action_steps = {n_action_steps}
notes = {notes}
"""

TRIAL_TEMPLATE = """
[[evaluation.trials]]
trial = {trial}
episode = {episode}
score = {score}
notes = {notes}
"""


def quote(text: str) -> str:
    """A TOML string (a JSON string is one, as long as non-ASCII characters aren't escaped)."""
    return json.dumps(text, ensure_ascii=False)


def evaluation_path(policy: str) -> Path:
    return EVALUATIONS / f"{policy.split('/')[-1]}.toml"


def rollout_repo_id(hf_user: str, policy: str, variation: str) -> str:
    """Hub dataset with the recorded trials. LeRobot requires the name to start with rollout_."""
    return f"{hf_user}/rollout_{policy.split('/')[-1]}_{variation}"


def load_evaluations(path: Path) -> dict:
    """The parsed file, or {} if there is none yet."""
    if not path.exists():
        return {}
    try:
        return tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e


def load_existing(path: Path) -> dict:
    """The parsed file of an --evaluation argument: it must exist and name its policy."""
    if not path.is_file():
        raise ConfigError(f"{path} not found")
    raw = load_evaluations(path)
    if not raw.get("policy") or not raw.get("revision"):
        raise ConfigError(f"{path}: missing policy or revision at the top")
    return raw


def shown(path: Path) -> str:
    """The path as you would type it from the repo root."""
    path = path.resolve()
    return str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)


def find_section(raw: dict, variation: str) -> dict | None:
    return next((s for s in raw.get("evaluation", []) if s.get("variation") == variation), None)


@dataclass
class EvaluationWriter:
    """Adds one variation's section to the file with its first trial, then each trial after it."""

    path: Path
    policy: str
    revision: str
    scores: list[str]
    variation: str
    setup: str
    rollout: str
    duration_s: float
    n_action_steps: int
    notes: str
    trials: int = 0

    def add_trial(self, episode: int, score: str, notes: str) -> None:
        """Raises ConfigError, writing nothing, if the trial can't go at the end of the file."""
        raw = load_evaluations(self.path)
        text = ""
        if not raw:
            text += FILE_TEMPLATE.format(
                name=self.policy.split("/")[-1],
                scores=", ".join(self.scores),
                policy=quote(self.policy),
                revision=quote(self.revision),
            )
        if self.trials == 0:
            text += SECTION_TEMPLATE.format(
                variation=quote(self.variation),
                date=datetime.date.today().isoformat(),
                setup=quote(self.setup),
                rollout=quote(self.rollout),
                duration_s=self.duration_s,
                n_action_steps=self.n_action_steps,
                notes=quote(self.notes),
            )
        elif not raw.get("evaluation") or raw["evaluation"][-1].get("variation") != self.variation:
            raise ConfigError(
                f"{self.path}: the {self.variation!r} section must be the last one to add trials to it"
            )
        text += TRIAL_TEMPLATE.format(
            trial=self.trials + 1, episode=episode, score=quote(score), notes=quote(notes)
        )
        old = self.path.read_text() if self.path.exists() else ""
        if old and not old.endswith("\n"):
            text = "\n" + text
        try:
            tomllib.loads(old + text)
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{self.path}: can't add the trial: {e}") from e
        self.path.parent.mkdir(exist_ok=True)
        with self.path.open("a") as f:
            f.write(text)
        self.trials += 1


def card_text(raw: dict, section: dict) -> str:
    """The section as the description on the rollout dataset's Hub page."""
    lines = [
        f"Trials of `{raw['policy']}` (revision `{raw['revision']}`).",
        f"Variation **{section['variation']}**, on {section['setup']}, {section['date']}.",
        f"Up to {section['duration_s']:g} s per trial, {section['n_action_steps']} actions per prediction.",
    ]
    if section.get("notes", "").strip():
        lines.append(section["notes"].strip())
    trials = []
    for t in section.get("trials", []):
        notes = " ".join(t.get("notes", "").split())
        trials.append(
            f"- episode {t['episode']}: **{t['score']}**" + (f". {notes}" if notes else "")
        )
    return "\n\n".join([*lines, "\n".join(trials)])


def set_rollout_revision(path: Path, rollout: str, revision: str) -> None:
    """Write one section's rollout_revision, leaving the rest of the file as it is."""
    pattern = rf'(^rollout = "{re.escape(rollout)}".*\n(?:(?!\[).*\n)*?rollout_revision = )"[^"]*"'
    text, n = re.subn(pattern, rf'\g<1>"{revision}"', path.read_text(), flags=re.MULTILINE)
    if n != 1:
        raise ConfigError(
            f'{path}: expected one rollout_revision = "..." below rollout = "{rollout}"'
        )
    path.write_text(text)
