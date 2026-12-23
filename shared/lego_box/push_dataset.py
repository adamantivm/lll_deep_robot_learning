"""Push one recorded session to the Hugging Face Hub (private by default).

    python shared/lego_box/push_dataset.py --setup julian_desk --session main1

Pushes the local dataset that record.py wrote for that setup and session, to the same repo id
(<hub user>/lego_box_<setup>_<session>). Uses LeRobot's own push, so the Hub copy gets the
codebase-version tag that LeRobot needs to load it back. Run `hf auth login` once first.
"""

from __future__ import annotations

import argparse
import sys

from common import SETUP_HELP, ConfigError, dataset_root, load_config, repo_id_for


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--setup", required=True, help=SETUP_HELP)
    p.add_argument("--session", required=True, help="the session name you gave record.py")
    p.add_argument(
        "--public", action="store_true", help="make the Hub repo public (default: private)"
    )
    p.add_argument("--dry-run", action="store_true", help="check the local dataset, push nothing")
    args = p.parse_args()

    try:
        cfg = load_config(args.setup)
    except ConfigError as e:
        sys.exit(str(e))
    repo_id = repo_id_for(cfg, args.session)
    root = dataset_root(repo_id)
    if not root.exists():
        sys.exit(f"no local dataset at {root}: check --setup and --session")

    from lerobot.datasets.lerobot_dataset import (
        LeRobotDataset,  # slow import: only after the checks
    )

    ds = LeRobotDataset(repo_id, root=root)
    print(f"{repo_id}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames ({root})")
    if args.dry_run:
        return 0
    ds.push_to_hub(private=not args.public)
    print(f"pushed: https://huggingface.co/datasets/{repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
