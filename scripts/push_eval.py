"""Push the recorded trials of one evaluation to the Hugging Face Hub (private by default).

    python scripts/push_eval.py --evaluation evaluations/smolvla_lego_box_julian_desk_01b.toml \\
        --variation blue_lego

Pushes the dataset that run_eval.py recorded, with the scores and notes on its page and the run's log
in logs/, and writes the pushed version to the evaluation file: commit it afterwards. To
change the notes on the page, edit the file and push again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared" / "lib"))
from common import ConfigError, dataset_root
from evaluation_file import (
    card_text,
    find_section,
    load_existing,
    set_rollout_revision,
)
from run_eval import log_path


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--evaluation", type=Path, required=True, help="the evaluation file")
    ap.add_argument("--variation", required=True, help="the name you gave run_eval.py")
    ap.add_argument("--public", action="store_true", help="make the Hub repo public")
    ap.add_argument("--dry-run", action="store_true", help="show what would be pushed")
    args = ap.parse_args()

    path = args.evaluation
    try:
        raw = load_existing(path)
    except ConfigError as e:
        sys.exit(str(e))
    section = find_section(raw, args.variation)
    if not section:
        names = ", ".join(str(s.get("variation")) for s in raw.get("evaluation", [])) or "none"
        sys.exit(f"{path} has no variation {args.variation!r}. It has: {names}")
    repo_id = section.get("rollout")
    if not repo_id:
        sys.exit(f"variation {args.variation!r} has no recorded trials (scored by hand)")
    root = dataset_root(repo_id)
    if not root.exists():
        sys.exit(f"no local dataset at {root}")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # slow import: after the checks

    ds = LeRobotDataset(repo_id, root=root)
    episodes = [t.get("episode") for t in section.get("trials", [])]
    if episodes != list(range(ds.meta.total_episodes)):
        sys.exit(f"{path} lists episodes {episodes}, the dataset has {ds.meta.total_episodes}")
    description, log = card_text(raw, section), log_path(repo_id)
    print(f"{repo_id}: {ds.meta.total_episodes} episodes ({root})")
    print(f"log: {log if log.exists() else 'none'}\n\n{description}\n")
    if args.dry_run:
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    ds.push_to_hub(private=not args.public, dataset_description=description)
    if log.exists():
        api.upload_file(
            path_or_fileobj=log, path_in_repo="logs/run.log", repo_id=repo_id, repo_type="dataset"
        )
    set_rollout_revision(path, repo_id, api.dataset_info(repo_id).sha)
    print(f"pushed: https://huggingface.co/datasets/{repo_id}\nUpdated {path}: commit it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
