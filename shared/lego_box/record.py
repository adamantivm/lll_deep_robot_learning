"""Record one session of Lego box demonstrations into a LeRobot dataset.

    python shared/lego_box/record.py --setup <your setup> --session smoke --num-episodes 10

The dataset is <hub user>/lego_box_<setup>_<session>, kept locally in ~/.cache/huggingface/lerobot/
(nothing is pushed). Add episodes to an existing session with --resume.

Every episode starts and ends at the shared rest pose (common.REST_POSE): fully folded, wrist up,
gripper open. The teleop comes from your setup's [teleop] type:
- "vr": starts the vr-teleop relay and the vr-teleop-kit recorder (_vr_record.py). Episodes are
  controlled with B on the driving controller; saving first returns the arm to rest automatically.
- "leader": LeRobot's record loop with your leader arm (_leader_record.py), controlled from the
  keyboard. You bring the leader back to rest yourself before saving.
Both print their controls at startup. Still frames at the start of an episode are trimmed, and an
episode that starts or ends away from the rest pose gets a warning.

VR only: anything after `--` goes to the kit recorder, e.g. `-- --no-sounds`.
At startup the follower moves (to rest, or to the leader's pose): make sure it is clear and powered.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import (
    FPS,
    REST_POSE,
    SETUP_HELP,
    TASK,
    UNPARK_POSE,
    Config,
    ConfigError,
    dataset_root,
    load_config,
    repo_id_for,
)

# vr-teleop.toml [teleop] keys the kit recorder understands, and how they reach it.
RECORDER_FLAGS = {"hand": "--hand"}
VIA_ENV = {"stale_timeout_s": "LEGO_BOX_STALE_TIMEOUT_S"}
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def vr_pose(pose: dict[str, float], signs: list[float]) -> str:
    """A follower pose (REST_POSE, UNPARK_POSE) as the kit expects it: five radians in the IK
    model's frame."""
    return ",".join(
        f"{math.radians(s * pose[f'{j}.pos']):.4f}" for j, s in zip(ARM_JOINTS, signs, strict=True)
    )


def record_vr(cfg: Config, args, repo_id: str, extra: list[str]) -> int:
    sys.path.insert(0, str(HERE.parent / "vr_teleop"))
    import vr_teleop  # relay, URDF and certificate helpers

    vr = tomllib.loads(cfg.vr_config.read_text())
    port = int(vr.get("relay", {}).get("port", 8443))
    signs = vr.get("robot", {}).get("joint_signs", "1,1,1,1,1")
    sign_list = [float(s) for s in signs.split(",")]
    env = dict(
        os.environ,
        SO101_URDF=str(vr_teleop.URDF),
        HF_LEROBOT_CALIBRATION=str(cfg.calibration_dir),
        LEGO_BOX_CONFIG=str(cfg.path.resolve()),
        SO101_REST_POSE=vr_pose(REST_POSE, sign_list),
    )
    if args.unpark:
        env["LEGO_BOX_UNPARK_POSE"] = vr_pose(UNPARK_POSE, sign_list)

    flags = [
        "--port",
        cfg.robot_port,
        "--id",
        cfg.robot_id,
        "--ws-url",
        f"wss://127.0.0.1:{port}/ws",
        "--repo-id",
        repo_id,
        "--task",
        TASK,
        "--fps",
        str(FPS),
        "--joint-signs",
        signs,
        "--num-episodes",
        str(args.num_episodes),
        "--episode-time-s",
        str(args.episode_time_s),
    ]
    for key, value in vr.get("teleop", {}).items():
        if key in RECORDER_FLAGS:
            flags += [RECORDER_FLAGS[key], str(value)]
        elif key in VIA_ENV:
            env[VIA_ENV[key]] = str(value)
        else:
            print(
                f"warning: {cfg.vr_config} [teleop] {key} is not supported while recording; ignored"
            )
    if args.resume:
        flags.append("--resume")
    if args.display_data:
        flags.append("--display-data")

    relay_cmd = [
        vr_teleop.shutil.which("vr-teleop-relay") or "vr-teleop-relay",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--ssl-keyfile",
        str(vr_teleop.KEY),
        "--ssl-certfile",
        str(vr_teleop.CERT),
    ]
    record_cmd = [sys.executable, str(HERE / "_vr_record.py"), *flags, *extra]
    if args.dry_run:
        for k in (
            "SO101_URDF",
            "HF_LEROBOT_CALIBRATION",
            "LEGO_BOX_CONFIG",
            "SO101_REST_POSE",
            "LEGO_BOX_UNPARK_POSE",
            *VIA_ENV.values(),
        ):
            if k in env:
                print(f"{k}={env[k]}")
        print("relay: ", " ".join(relay_cmd))
        print("record:", " ".join(record_cmd))
        return 0

    vr_teleop.ensure_urdf()
    vr_teleop.ensure_cert()
    relay = subprocess.Popen(relay_cmd, env=env)
    try:
        time.sleep(2)
        if relay.poll() is not None:
            sys.exit(
                "the relay exited at startup (port already in use? is vr_teleop.py still running?)"
            )
        print(
            f"\n>>> On the Quest browser open: https://<this computer's LAN IP>:{port}/\n"
            f"    (run `hostname -I` on the host, not in the container)\n"
            f">>> Recording into {repo_id}\n"
        )
        return run(record_cmd, env)
    finally:
        vr_teleop.stop(relay)


def record_leader(cfg: Config, args, repo_id: str, root: Path) -> int:
    cmd = [
        sys.executable,
        str(HERE / "_leader_record.py"),
        "--setup",
        str(cfg.path),
        "--repo-id",
        repo_id,
        "--root",
        str(root),
        "--num-episodes",
        str(args.num_episodes),
        "--episode-time-s",
        str(args.episode_time_s),
    ]
    cmd += ["--resume"] * args.resume + ["--display-data"] * args.display_data
    if args.dry_run:
        print("record:", " ".join(cmd))
        return 0
    print(f"\n>>> Recording into {repo_id}\n")
    return run(cmd, dict(os.environ))


def run(cmd: list[str], env: dict) -> int:
    proc = subprocess.Popen(cmd, env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:  # Ctrl-C reached the recorder too; let it release the torque
        return proc.wait()


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--setup", required=True, help=SETUP_HELP)
    ap.add_argument(
        "--session",
        required=True,
        help="short session name (letters, digits, underscores), e.g. smoke or grid1",
    )
    ap.add_argument("--num-episodes", type=int, default=10)
    ap.add_argument(
        "--episode-time-s",
        type=float,
        default=40,
        help="hard cap per episode; normally you end it earlier",
    )
    ap.add_argument("--resume", action="store_true", help="add episodes to an existing session")
    ap.add_argument(
        "--display-data", action="store_true", help="live rerun view of cameras and joints"
    )
    ap.add_argument(
        "--unpark",
        action="store_true",
        help="VR only: when B starts an episode, the arm first moves from rest to the unpark pose "
        "(gripper pointing down; recorded), then you teleop from there",
    )
    ap.add_argument("--dry-run", action="store_true", help="print what would run and exit")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args, extra = ap.parse_args(argv[:split]), argv[split + 1 :]

    try:
        cfg = load_config(args.setup)
    except ConfigError as e:
        sys.exit(str(e))
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.session):
        sys.exit("--session may only use letters, digits and underscores")
    if extra and cfg.teleop != "vr":
        sys.exit("arguments after `--` are only for the VR recorder")
    if args.unpark and cfg.teleop != "vr":
        sys.exit("--unpark is only for VR teleop (with a leader arm, unfold it by hand)")

    repo_id = repo_id_for(cfg, args.session)
    root = dataset_root(repo_id)
    if root.exists() and not args.resume:
        sys.exit(
            f"{repo_id} already exists ({root}). Use --resume to add episodes, or another --session."
        )
    if args.resume and not root.exists():
        sys.exit(f"--resume: {repo_id} doesn't exist yet ({root}).")
    if args.dry_run:
        print(f"dataset: {repo_id} -> {root}")

    if cfg.teleop == "vr":
        return record_vr(cfg, args, repo_id, extra)
    return record_leader(cfg, args, repo_id, root)


if __name__ == "__main__":
    sys.exit(main())
