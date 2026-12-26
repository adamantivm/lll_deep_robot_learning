"""Push one recorded session to the Hugging Face Hub (private by default).

    python scripts/push_dataset.py --setup julian_desk --task lego_box --session main1

Pushes the local dataset that record.py wrote, to the same repo id (<hub user>/<task>_<setup>_<session>).
The notes and bad episodes in recordings/<task>_<setup>_<session>.toml go on the dataset's page, and
the pushed version is written back to that file: commit it afterwards. To change the notes on the
page, edit the file and push again. Uses LeRobot's own push, so the Hub copy gets the
codebase-version tag that LeRobot needs to load it back. Run `hf auth login` once first.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared" / "lib"))
from common import (
    SETUP_HELP,
    TASK_HELP,
    ConfigError,
    dataset_root,
    load_config,
    load_task,
    repo_id_for,
)
from recording_file import create_recording, load_recording, recording_path, set_revision


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--setup", required=True, help=SETUP_HELP)
    p.add_argument("--task", required=True, help=TASK_HELP)
    p.add_argument("--session", required=True, help="the session name you gave record.py")
    p.add_argument(
        "--public", action="store_true", help="make the Hub repo public (default: private)"
    )
    p.add_argument("--dry-run", action="store_true", help="check the local dataset, push nothing")
    args = p.parse_args()

    try:
        cfg = load_config(args.setup)
        task = load_task(args.task)
    except ConfigError as e:
        sys.exit(str(e))
    repo_id = repo_id_for(cfg, task.name, args.session)
    root = dataset_root(repo_id)
    if not root.exists():
        sys.exit(f"no local dataset at {root}: check --setup, --task and --session")

    from lerobot.datasets.lerobot_dataset import (
        LeRobotDataset,  # slow import: only after the checks
    )

    ds = LeRobotDataset(repo_id, root=root)
    print(f"{repo_id}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames ({root})")

    path = recording_path(repo_id)
    if not args.dry_run:
        create_recording(repo_id, task.name, cfg.setup)
    bad = []
    description = ""
    if path.exists():
        try:
            recording = load_recording(path)
        except ConfigError as e:
            sys.exit(str(e))
        if recording.dataset != repo_id:
            sys.exit(f"{path} is about {recording.dataset}, not {repo_id}")
        bad, description = sorted(recording.bad_episodes), recording.card_text()
        if out := [n for n in bad if not 0 <= n < ds.meta.total_episodes]:
            sys.exit(f"{path}: no episodes {out} (they go from 0 to {ds.meta.total_episodes - 1})")
    print(f"{path}: bad episodes {bad or 'none'}, notes {'yes' if description else 'none'}")
    if args.dry_run:
        return 0

    ds.push_to_hub(private=not args.public, dataset_description=description)
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(repo_id).sha
    set_revision(path, revision)
    print(f"pushed: https://huggingface.co/datasets/{repo_id}")
    print(f"Updated {path}: commit it. To train on exactly this version, put in the run file:")
    print(f'  dataset.repo_id = "{repo_id}"\n  dataset.revision = "{revision}"')
    if bad:
        print(f"  dataset.exclude_episodes = {bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
