#!/usr/bin/env python
"""Teleoperate a real SO-101 with a Meta Quest (vr-teleop-kit).

    python shared/vr_teleop/vr_teleop.py --config setups/<setup>/vr-teleop.toml

Starts the kit's relay (HTTPS + WebSocket on the LAN) and runs the kit's
SO-101 teleop script with flags built from the TOML config. Anything after
`--` is passed through to the script, e.g. `... --config x.toml -- --hand left`.
On first use it fetches the SO-101 URDF and makes a self-signed certificate,
both under outputs/. Stop with Ctrl-C: the script releases the arm's torque.
See README.md next to this file.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KIT = REPO / "shared" / "vr_teleop" / "vr-teleop-kit"
OUTPUTS = REPO / "outputs" / "vr_teleop"
URDF_REPO = "https://github.com/TheRobotStudio/SO-ARM100"
URDF = OUTPUTS / "SO-ARM100" / "Simulation" / "SO101" / "so101_new_calib.urdf"
CERT, KEY = OUTPUTS / "certs" / "cert.pem", OUTPUTS / "certs" / "key.pem"
SCRIPT = KIT / "examples" / "teleop_so101.py"


def ensure_urdf() -> None:
    if URDF.exists():
        return
    print(f"==> Fetching the SO-101 URDF into {URDF.parents[2]}")
    dest = URDF.parents[2]
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                    URDF_REPO, str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "Simulation/SO101"], check=True)


def ensure_cert() -> None:
    if CERT.exists() and KEY.exists():
        return
    print(f"==> Creating a self-signed HTTPS certificate in {CERT.parent}")
    CERT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                    "-keyout", str(KEY), "-out", str(CERT), "-subj", "/CN=vr-teleop"],
                   check=True, capture_output=True)


def to_flags(section: dict) -> list[str]:
    """{"stale_timeout_s": 0.4, "skip_calibration_check": true} ->
    ["--stale-timeout-s", "0.4", "--skip-calibration-check"]"""
    flags: list[str] = []
    for key, value in section.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            flags += [flag] if value else []
        elif isinstance(value, list):
            for item in value:
                flags += [flag, str(item)]
        else:
            flags += [flag, str(value)]
    return flags


def stop(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path, help="your TOML config (see config.example.toml)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args, extra = ap.parse_args(argv[:split]), argv[split + 1:]  # after --: passed to the kit script

    cfg = tomllib.loads(args.config.read_text())
    # The robot is described in the setup.toml next to the config; its own [robot] can override it.
    setup = args.config.resolve().parent / "setup.toml"
    robot = tomllib.loads(setup.read_text()).get("robot", {}) if setup.is_file() else {}
    robot, relay = {**robot, **cfg.get("robot", {})}, cfg.get("relay", {})
    if missing := [key for key in ("port", "id") if key not in robot]:
        sys.exit(f"missing [robot] {', '.join(missing)}: set it in {setup}")
    if not SCRIPT.exists():
        sys.exit(f"vr-teleop-kit not found at {KIT}; run: git submodule update --init")
    ensure_urdf()
    ensure_cert()

    env = dict(os.environ, SO101_URDF=str(URDF))
    if "calibration_dir" in robot:  # LeRobot reads <dir>/robots/so_follower/<id>.json
        env["HF_LEROBOT_CALIBRATION"] = str((REPO / robot["calibration_dir"]).resolve())
    port = int(relay.get("port", 8443))

    flags = ["--port", robot["port"], "--id", robot["id"], "--ws-url", f"wss://127.0.0.1:{port}/ws"]
    if "joint_signs" in robot:
        flags += ["--joint-signs", robot["joint_signs"]]
    flags += to_flags(cfg.get("teleop", {}))

    relay_cmd = [shutil.which("vr-teleop-relay") or "vr-teleop-relay", "--host", "0.0.0.0",
                 "--port", str(port), "--ssl-keyfile", str(KEY), "--ssl-certfile", str(CERT)]
    script_cmd = [sys.executable, str(SCRIPT), *flags, *extra]
    if args.dry_run:
        for k in ("SO101_URDF", "HF_LEROBOT_CALIBRATION"):
            if k in env:
                print(f"{k}={env[k]}")
        print("relay: ", " ".join(relay_cmd))
        print("script:", " ".join(script_cmd))
        return 0

    relay_proc = subprocess.Popen(relay_cmd, env=env)
    try:
        time.sleep(2)
        if relay_proc.poll() is not None:
            sys.exit("the relay exited at startup (port already in use?)")
        print(f"\n>>> On the Quest browser open: https://<this computer's LAN IP>:{port}/\n"
              f"    (run `hostname -I` on the host, not in the container)\n")
        proc = subprocess.Popen(script_cmd, env=env)
        try:
            return proc.wait()
        except KeyboardInterrupt:  # Ctrl-C reached the script too; let it release torque
            return proc.wait()
    finally:
        stop(relay_proc)


if __name__ == "__main__":
    sys.exit(main())
