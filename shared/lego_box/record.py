"""Record one session of Lego box demonstrations into a LeRobot dataset.

    python shared/lego_box/record.py --config playground/<you>/lego_box.toml --session smoke --num-episodes 10

The dataset is <hub user>/lego_box_<setup>_<session>, kept locally in ~/.cache/huggingface/lerobot/
(nothing is pushed). Add episodes to an existing session with --resume.

Teleop "vr": starts the vr-teleop relay and the vr-teleop-kit recorder with the fixed lego_box settings
(fps, task text, joint units) and your cameras. Each episode waits for B on the controller to start;
B again saves it, Y throws it away (it is never written). Esc on the keyboard ends the session.
Teleop "leader": not implemented yet.

Anything after `--` goes to the kit recorder, e.g. `-- --display-data`.
At startup the arm ramps to its rest pose: make sure it is clear and powered.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "vr_teleop"))
import vr_teleop  # noqa: E402  (relay, URDF and certificate helpers)
from common import FPS, TASK, ConfigError, load_config  # noqa: E402

# vr-teleop.toml [teleop] keys the kit recorder understands, and how they reach it.
RECORDER_FLAGS = {"hand": "--hand"}
VIA_ENV = {"stale_timeout_s": "LEGO_BOX_STALE_TIMEOUT_S"}


def dataset_root(repo_id: str) -> Path:
    base = os.environ.get("HF_LEROBOT_HOME") or Path.home() / ".cache" / "huggingface" / "lerobot"
    return Path(base) / repo_id


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="your personal config, e.g. playground/<you>/lego_box.toml")
    ap.add_argument("--session", required=True,
                    help="short session name (letters, digits, underscores), e.g. smoke or grid1")
    ap.add_argument("--num-episodes", type=int, default=10)
    ap.add_argument("--episode-time-s", type=float, default=40,
                    help="hard cap per episode; normally you end it earlier with B")
    ap.add_argument("--resume", action="store_true", help="add episodes to an existing session")
    ap.add_argument("--dry-run", action="store_true", help="print what would run and exit")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args, extra = ap.parse_args(argv[:split]), argv[split + 1:]

    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        sys.exit(str(e))
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.session):
        sys.exit("--session may only use letters, digits and underscores")
    if cfg.teleop != "vr":
        sys.exit("Recording with a leader arm is not implemented yet (only teleop type \"vr\").")

    repo_id = f"{cfg.hf_user}/lego_box_{cfg.setup}_{args.session}"
    root = dataset_root(repo_id)
    if root.exists() and not args.resume:
        sys.exit(f"{repo_id} already exists ({root}). Use --resume to add episodes, or another --session.")
    if args.resume and not root.exists():
        sys.exit(f"--resume: {repo_id} doesn't exist yet ({root}).")

    vr = tomllib.loads(cfg.vr_config.read_text())
    port = int(vr.get("relay", {}).get("port", 8443))
    env = dict(os.environ, SO101_URDF=str(vr_teleop.URDF), HF_LEROBOT_CALIBRATION=str(cfg.calibration_dir),
               LEGO_BOX_CONFIG=str(cfg.path.resolve()))

    flags = ["--port", cfg.robot_port, "--id", cfg.robot_id, "--ws-url", f"wss://127.0.0.1:{port}/ws",
             "--repo-id", repo_id, "--task", TASK, "--fps", str(FPS),
             "--num-episodes", str(args.num_episodes), "--episode-time-s", str(args.episode_time_s)]
    if "joint_signs" in vr.get("robot", {}):
        flags += ["--joint-signs", vr["robot"]["joint_signs"]]
    for key, value in vr.get("teleop", {}).items():
        if key in RECORDER_FLAGS:
            flags += [RECORDER_FLAGS[key], str(value)]
        elif key in VIA_ENV:
            env[VIA_ENV[key]] = str(value)
        else:
            print(f"warning: {cfg.vr_config} [teleop] {key} is not supported while recording; ignored")
    if args.resume:
        flags.append("--resume")

    relay_cmd = [vr_teleop.shutil.which("vr-teleop-relay") or "vr-teleop-relay", "--host", "0.0.0.0",
                 "--port", str(port), "--ssl-keyfile", str(vr_teleop.KEY), "--ssl-certfile", str(vr_teleop.CERT)]
    record_cmd = [sys.executable, str(HERE / "_vr_record.py"), *flags, *extra]
    if args.dry_run:
        for k in ("SO101_URDF", "HF_LEROBOT_CALIBRATION", "LEGO_BOX_CONFIG", *VIA_ENV.values()):
            if k in env:
                print(f"{k}={env[k]}")
        print("relay: ", " ".join(relay_cmd))
        print("record:", " ".join(record_cmd))
        print(f"dataset: {repo_id} -> {root}")
        return 0

    vr_teleop.ensure_urdf()
    vr_teleop.ensure_cert()
    relay = subprocess.Popen(relay_cmd, env=env)
    try:
        time.sleep(2)
        if relay.poll() is not None:
            sys.exit("the relay exited at startup (port already in use? is vr_teleop.py still running?)")
        print(f"\n>>> On the Quest browser open: https://<this computer's LAN IP>:{port}/\n"
              f"    (run `hostname -I` on the host, not in the container)\n"
              f">>> Recording into {repo_id}\n")
        proc = subprocess.Popen(record_cmd, env=env)
        try:
            return proc.wait()
        except KeyboardInterrupt:  # Ctrl-C reached the recorder too; let it release the torque
            return proc.wait()
    finally:
        vr_teleop.stop(relay)


if __name__ == "__main__":
    sys.exit(main())
