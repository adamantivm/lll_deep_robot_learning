"""Evaluate a trained policy on your arm: many trials, scored and recorded, with the model loaded once.

    # first evaluation of a model: creates evaluations/<model name>.toml
    python scripts/run_eval.py --setup julian_desk --task lego_box --variation stock \\
        --policy lazy-learners-lair/smolvla_lego_box_julian_desk_01b

    # another variation: adds a section to a file you already have, and runs the policy it names
    python scripts/run_eval.py --setup julian_desk --task lego_box --variation blue_lego \\
        --evaluation evaluations/smolvla_lego_box_julian_desk_01b.toml

Each trial waits for Enter, runs the policy from the starting pose, moves the arm back, and asks for a
score and a note. The scores go to the evaluation file, and the cameras, joints and actions
to a local dataset, rollout_<model name>_<variation>. Edit your notes in the file whenever you like
(save before the next trial is scored), then run push_eval.py.

Watch the arm and keep a hand near Ctrl-C or the power switch: a policy can move suddenly.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared" / "lib"))
from common import (
    FPS,
    OUTPUTS,
    SETUP_HELP,
    TASK_HELP,
    ConfigError,
    dataset_root,
    load_config,
    load_task,
)
from evaluation_file import (
    EvaluationWriter,
    evaluation_path,
    find_section,
    load_evaluations,
    load_existing,
    rollout_repo_id,
    shown,
)
from run_policy import check_rest, follower_config, trained_rename_map


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--setup", required=True, help=SETUP_HELP)
    ap.add_argument("--task", required=True, help=TASK_HELP)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--evaluation", type=Path, help="evaluation file to add to; its policy is the one that runs"
    )
    which.add_argument(
        "--policy",
        help="model: Hub repo id. Uses evaluations/<model name>.toml, created if there is none",
    )
    ap.add_argument(
        "--variation",
        required=True,
        help="short name of what is different this time (letters, digits, underscores), e.g. blue_lego",
    )
    ap.add_argument(
        "--notes", default="", help="the conditions; you can also write them in the file"
    )
    ap.add_argument("--duration", type=float, default=40, help="seconds per trial (default 40)")
    ap.add_argument(
        "--n-action-steps",
        type=int,
        help="actions played per prediction (default: the model's, 50 for SmolVLA)",
    )
    ap.add_argument("--display-data", action="store_true", help="show cameras and joints in Rerun")
    ap.add_argument("--dry-run", action="store_true", help="check everything, move nothing")
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_]+", args.variation):
        sys.exit("--variation may only use letters, digits and underscores")
    try:
        if args.evaluation:
            args.policy = load_existing(args.evaluation)["policy"]
    except ConfigError as e:
        sys.exit(str(e))
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.policy) or Path(args.policy).exists():
        sys.exit("--policy must be a model on the Hub, so that the scores name an exact version")
    if args.duration <= 0:
        sys.exit("--duration must be more than 0")
    if not args.dry_run and not sys.stdin.isatty():
        sys.exit("run this in a terminal: it asks for a score after every trial")

    path = args.evaluation or evaluation_path(args.policy)
    try:
        cfg = load_config(args.setup)
        task = load_task(args.task)
        robot = follower_config(cfg, with_cameras=True)
        evaluations = load_evaluations(path)
    except ConfigError as e:
        sys.exit(str(e))
    if not task.trial_scores:
        sys.exit(f"tasks/{task.name}.toml has no trial_scores")
    if find_section(evaluations, args.variation):
        sys.exit(f"{path} already has a variation {args.variation!r}: choose another name")
    repo_id = rollout_repo_id(cfg.hf_user, args.policy, args.variation)
    root = dataset_root(repo_id)
    if root.exists():
        sys.exit(f"{root} already exists: choose another --variation, or delete it")

    # Load the model from the snapshot folder of one commit, so the revision we write is what ran.
    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(args.policy))
    revision = snapshot.name
    if evaluations and not revision.startswith(evaluations.get("revision") or "-"):
        sys.exit(f"{path} is about revision {evaluations.get('revision')}, the Hub has {revision}")

    import lerobot.policies  # noqa: F401 - registers the policy types
    from eval_strategy import EvalStrategyConfig
    from lerobot.configs.dataset import DatasetRecordConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.rollout.configs import RolloutConfig
    from lerobot.scripts.lerobot_rollout import rollout

    policy = PreTrainedConfig.from_pretrained(snapshot)
    policy.pretrained_path = snapshot
    if args.n_action_steps:
        policy.n_action_steps = args.n_action_steps
    writer = EvaluationWriter(
        path=path,
        policy=args.policy,
        revision=revision,
        scores=task.trial_scores,
        variation=args.variation,
        setup=cfg.setup,
        rollout=repo_id,
        duration_s=args.duration,
        n_action_steps=policy.n_action_steps,
        notes=args.notes,
    )
    rollout_cfg = RolloutConfig(
        robot=robot,
        policy=policy,
        strategy=EvalStrategyConfig(writer=writer, log_file=log_path(repo_id)),
        dataset=DatasetRecordConfig(
            repo_id=repo_id,
            single_task=task.instruction,
            root=root,
            fps=FPS,
            push_to_hub=False,
            no_stamp=True,
        ),
        task=task.instruction,
        fps=FPS,
        duration=args.duration,
        rename_map=trained_rename_map(str(snapshot)),
        display_data=args.display_data,
        play_sounds=False,
        return_to_initial_position=True,
    )
    print(
        f"policy {args.policy} @ {revision[:7]}, {policy.n_action_steps} actions per prediction, "
        f"up to {args.duration:g} s per trial\n"
        f"scores: {shown(path)} ({'adding to it' if evaluations else 'new file'})\ntrials: {root}"
    )
    if args.dry_run:
        return 0

    check_rest(cfg)
    print("Loading the model (~30 s). The arm holds its pose until you start the first trial.")
    try:
        rollout(rollout_cfg)
    finally:
        if writer.trials == 0 and root.exists():
            shutil.rmtree(root)  # created by this run, and empty
    if writer.trials:
        print(
            f"\n{writer.trials} trials in {shown(path)}. Finish your notes there, then:\n"
            f"  python scripts/push_eval.py --evaluation {shown(path)} --variation {args.variation}"
        )
    return 0


def log_path(repo_id: str) -> Path:
    return OUTPUTS / "evaluations" / repo_id.split("/")[-1] / "run.log"


if __name__ == "__main__":
    sys.exit(main())
