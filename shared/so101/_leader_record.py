"""Record episodes with a leader arm, using LeRobot's own record loop. Started by record.py,
not by hand.

Before recording, the leader must be in the rest pose (it waits until it is), then the follower
ramps slowly to the leader's pose, so it never jumps when teleop starts. Each episode waits in READY
(teleop live, nothing saved) until → is pressed. The leader has no motors to move it, so returning to
rest at the end of an episode is done by hand; _recording.py warns if an episode ends away from it.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _recording import install_start_gate, phase, rest_offsets
from lerobot.configs.dataset import DatasetRecordConfig
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.scripts import lerobot_record
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig
from lerobot.utils.utils import init_logging
from so101_common import FPS, Config, camera_configs, load_config, load_task
from vr_teleop_kit.lerobot.so101_utils import presync_goal_positions, ramp_to_rest

logger = logging.getLogger("so101")

CONTROLS = """
──────────── SO-101 recording controls (leader arm) ────────────
  Keyboard, in this terminal's session (macOS: allow the terminal under
  System Settings → Privacy & Security → Accessibility / Input Monitoring).
  READY      teleop is live, nothing is saved
             →    start recording
             Esc  end the session
  RECORDING  bring the leader back to the rest pose, then
             →    SAVE the episode
             ←    DISCARD it and go back to READY
             Esc  save it and end the session
  Rest pose: fully folded, wrist up, gripper open. Episodes start and end there.
  After an episode ends, wait for the READY banner: keys pressed while it saves are ignored.
  Still frames before the first motion are not recorded (except the last 0.3 s).
──────────────────────────────────────────────────────────────────
"""


def follower_config(cfg: Config, **kwargs) -> SO101FollowerConfig:
    return SO101FollowerConfig(
        port=cfg.robot_port,
        id=cfg.robot_id,
        use_degrees=True,
        calibration_dir=cfg.calibration_file.parent,
        **kwargs,
    )


def leader_config(cfg: Config) -> SO101LeaderConfig:
    return SO101LeaderConfig(
        port=cfg.leader_port,
        id=cfg.leader_id,
        use_degrees=True,
        calibration_dir=cfg.leader_calibration_file.parent,
    )


def bring_follower_to_leader(cfg: Config) -> None:
    """Wait for the leader to be at rest, then ramp the follower to it and leave it holding there."""
    leader = SO101Leader(leader_config(cfg))
    leader.connect()
    try:
        while off := rest_offsets(pose := leader.get_action()):
            print(
                "\nPut the leader arm in the rest pose (fully folded, wrist up, gripper open).\n"
                f"Off by: {', '.join(off)}"
            )
            input("ENTER to check again (Ctrl-C to quit)... ")
    finally:
        leader.disconnect()
    # Goal := present before torque comes on, so the follower doesn't snap to a stale goal.
    presync_goal_positions(cfg.robot_port)
    follower = SO101Follower(follower_config(cfg, disable_torque_on_disconnect=False))
    follower.connect()
    try:
        ramp_to_rest(follower, pose, duration_s=3.0, steps=90, logger=logger)
    finally:
        follower.disconnect()  # torque stays on: record()'s connect finds it already there


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--setup", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--num-episodes", type=int, required=True)
    ap.add_argument("--episode-time-s", type=float, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--display-data", action="store_true")
    args = ap.parse_args()

    init_logging()
    logger.setLevel(logging.INFO)
    cfg = load_config(args.setup)

    bring_follower_to_leader(cfg)
    install_start_gate(recording="RECORDING: end at the rest pose, then → saves, ← discards.")
    phase["ready_hint"] = "→ to record  ·  Esc to end the session"
    print(CONTROLS, flush=True)
    lerobot_record.record(
        lerobot_record.RecordConfig(
            robot=follower_config(cfg, cameras=camera_configs(cfg)),
            teleop=leader_config(cfg),
            dataset=DatasetRecordConfig(
                repo_id=args.repo_id,
                root=args.root,  # explicit: resume() refuses root=None
                single_task=load_task(args.task).instruction,
                fps=FPS,
                episode_time_s=args.episode_time_s,
                reset_time_s=0,  # the READY gate gives unlimited time between episodes
                num_episodes=args.num_episodes,
                push_to_hub=False,
                no_stamp=True,  # stable name, so --resume works
            ),
            display_data=args.display_data,
            resume=args.resume,
        ),
    )


if __name__ == "__main__":
    main()
