"""Run a trained policy on your arm: one trial, from the rest pose and back.

    python shared/so101/run_policy.py --setup julian_desk --task lego_box \\
        --policy lazy-learners-lair/smolvla_lego_box_julian_desk_01 --display-data

Uses LeRobot's lerobot-rollout with the robot, calibration and cameras of your setup (built by the
same code as recording, so the policy sees the same images it was trained on), the task's instruction,
and the camera renaming the model was trained with (from its train_config.json). The arm must be
in the rest pose: every training episode starts there. At the end (time up or Ctrl-C) the arm
moves back to where it started.

Watch the arm and keep a hand near Ctrl-C or the power switch: a new policy can move suddenly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from so101_common import (
    FPS,
    SETUP_HELP,
    TASK_HELP,
    USE_DEGREES,
    Config,
    ConfigError,
    camera_configs,
    load_config,
    load_task,
    rest_offsets,
)


def follower_config(cfg: Config, with_cameras: bool):
    from lerobot.robots.so_follower import SO101FollowerConfig

    return SO101FollowerConfig(
        port=cfg.robot_port,
        id=cfg.robot_id,
        use_degrees=USE_DEGREES,
        calibration_dir=cfg.calibration_file.parent,
        cameras=camera_configs(cfg) if with_cameras else {},
    )


def trained_rename_map(policy: str) -> dict[str, str]:
    """The camera renaming the model was trained with, e.g. top → camera1 for SmolVLA."""
    local = Path(policy) / "train_config.json"
    if local.exists():
        path = local
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(policy, "train_config.json")
    return json.loads(Path(path).read_text()).get("rename_map") or {}


def check_rest(cfg: Config) -> None:
    """Exit unless the arm is in the rest pose. Reads the joints only (no cameras)."""
    from lerobot.robots.so_follower import SO101Follower

    robot = SO101Follower(follower_config(cfg, with_cameras=False))
    robot.connect()
    try:
        off = rest_offsets(robot.get_observation())
    finally:
        robot.disconnect()  # torque off: you can move the arm by hand
    if off:
        sys.exit(
            "The arm is not in the rest pose (fully folded, wrist up, gripper open).\n"
            f"Off by: {', '.join(off)}. Move it there by hand and run again."
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--setup", required=True, help=SETUP_HELP)
    ap.add_argument("--task", required=True, help=TASK_HELP)
    ap.add_argument("--policy", required=True, help="model: Hub repo id or local checkpoint folder")
    ap.add_argument("--duration", type=float, default=40, help="seconds per trial (default 40)")
    ap.add_argument(
        "--n-action-steps",
        type=int,
        help="actions played per prediction (default: the model's, 50 for SmolVLA); "
        "lower reacts sooner but pauses more often",
    )
    ap.add_argument("--display-data", action="store_true", help="show cameras and joints in Rerun")
    ap.add_argument(
        "--dry-run", action="store_true", help="build the config and load the model, move nothing"
    )
    args = ap.parse_args()

    try:
        cfg = load_config(args.setup)
        task = load_task(args.task)
        robot = follower_config(cfg, with_cameras=True)
    except ConfigError as e:
        sys.exit(str(e))

    import lerobot.policies  # noqa: F401 - registers the policy types
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.rollout.configs import RolloutConfig
    from lerobot.scripts.lerobot_rollout import rollout

    policy = PreTrainedConfig.from_pretrained(args.policy)
    policy.pretrained_path = args.policy
    if args.n_action_steps:
        policy.n_action_steps = args.n_action_steps
    rename_map = trained_rename_map(args.policy)

    rollout_cfg = RolloutConfig(
        robot=robot,
        policy=policy,
        task=task.instruction,
        fps=FPS,
        duration=args.duration,
        rename_map=rename_map,
        display_data=args.display_data,
        return_to_initial_position=True,
    )
    print(
        f"policy {args.policy} ({policy.type}, {getattr(policy, 'n_action_steps', '?')} actions "
        f"per prediction) on {cfg.setup}, {args.duration:g} s, cameras renamed {rename_map or 'no'}"
    )
    if args.dry_run:
        return 0

    check_rest(cfg)
    print("Starting: the arm moves once the model is loaded (~30 s). Ctrl-C stops it.")
    rollout(rollout_cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
