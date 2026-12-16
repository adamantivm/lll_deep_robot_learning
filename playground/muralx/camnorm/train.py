"""Train on normalized data with stock ``lerobot-train``, then make the checkpoints normalize their own input.

    python -m camnorm train -- --dataset.repo_id=local/norm_b --dataset.root=outputs/... --policy.type=act ...

1. Every ``--dataset.root`` must be a camnorm-normalized dataset, all with the same profile (id and hash).
2. ``lerobot-train`` runs unchanged with the given arguments (training sees canonical frames; no camnorm step).
3. Each saved ``pretrained_model/policy_preprocessor.json`` gets the camnorm step inserted first, with the profile
   embedded, so at inference raw rig frames are normalized before anything else touches them.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .lerobot_step import CLASS_PATH
from .measure import CalibrationError
from .profile import Profile
from .render import profile_tag

PREPROCESSOR = "policy_preprocessor.json"


def dataset_roots(args: list[str]) -> list[Path]:
    roots = []
    for i, a in enumerate(args):
        if a.startswith("--dataset.root="):
            roots.append(Path(a.split("=", 1)[1]))
        elif a == "--dataset.root" and i + 1 < len(args):
            roots.append(Path(args[i + 1]))
    return roots


def output_dir(args: list[str]) -> Path | None:
    for i, a in enumerate(args):
        if a.startswith("--output_dir="):
            return Path(a.split("=", 1)[1])
        if a == "--output_dir" and i + 1 < len(args):
            return Path(args[i + 1])
    return None


def check_datasets(roots: list[Path]) -> tuple[str, str]:
    if not roots:
        raise CalibrationError("pass --dataset.root=<normalized dataset> so the profile can be checked")
    tags = {}
    for r in roots:
        t = profile_tag(r)
        if t is None:
            raise CalibrationError(f"{r} is not normalized (no camnorm stamp); run `python -m camnorm render` on it")
        tags[r] = t
    if len(set(tags.values())) > 1:
        lines = "\n".join(f"  {r}: {t[0]} ({t[1]})" for r, t in tags.items())
        raise CalibrationError(f"datasets were normalized with different profiles:\n{lines}")
    return next(iter(tags.values()))


def find_profile(tag: tuple[str, str], profile_dir: str | Path | None = None) -> Profile:
    prof = Profile.load(profile_dir or tag[0])
    if prof.hash != tag[1]:
        raise CalibrationError(f"profile {prof.id} on disk has hash {prof.hash}, the data was normalized with "
                               f"{tag[1]}; use the same profile files the data was rendered with")
    return prof


def patch_checkpoint(model_dir: str | Path, profile: Profile, cameras=("top", "wrist")) -> bool:
    """Insert the camnorm step first in a saved preprocessor. Returns False if it was already there."""
    path = Path(model_dir) / PREPROCESSOR
    cfg = json.loads(path.read_text())
    steps = cfg.setdefault("steps", [])
    if any(s.get("class") == CLASS_PATH or s.get("registry_name") == "camnorm" for s in steps):
        return False
    steps.insert(0, {"class": CLASS_PATH,
                     "config": {"profile": profile.to_json(), "calibration": None, "cameras": list(cameras)}})
    path.write_text(json.dumps(cfg, indent=2) + "\n")
    return True


def patch_all(out_dir: str | Path, profile: Profile) -> list[Path]:
    done = []
    for pre in sorted(Path(out_dir).rglob(PREPROCESSOR)):
        if patch_checkpoint(pre.parent, profile):
            done.append(pre.parent)
    return done


def train(args: list[str], profile_dir: str | None = None, runner=None) -> list[Path]:
    tag = check_datasets(dataset_roots(args))
    prof = find_profile(tag, profile_dir)
    out = output_dir(args)
    if out is None:
        raise CalibrationError("pass --output_dir=... so the checkpoints can be found and patched")
    cmd = [sys.executable, "-m", "lerobot.scripts.lerobot_train", *args]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    (runner or subprocess.run)(cmd, check=True, env=env)
    patched = patch_all(out, prof)
    if not patched:
        raise RuntimeError(f"no {PREPROCESSOR} found under {out}; did lerobot-train save a checkpoint?")
    return patched
