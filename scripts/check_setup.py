"""Check a setup (setups/<name>/setup.toml) before recording: config, ports, calibration, cameras, Hub login.

Never talks to the motors, so it is safe to run at any time:
    python scripts/check_setup.py --setup <your setup>

Camera snapshots are saved to outputs/check_setup/ so you can see what each camera sees.
"""

from __future__ import annotations

import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared" / "lib"))
from common import (
    FPS,
    HEIGHT,
    MAC,
    OUTPUTS,
    REPO_ROOT,
    WIDTH,
    ConfigError,
    camera_config,
    config_arg_parser,
    load_config,
)

results: list[tuple[str, str, str]] = []  # (status, check, detail)


def report(status: str, check: str, detail: str = "") -> None:
    results.append((status, check, detail))
    print(f"[{status:4}] {check}" + (f": {detail}" if detail else ""), flush=True)


def check_port(label: str, port: str | None) -> None:
    if not port:
        return
    if not Path(port).exists():
        report("FAIL", label, f"{port} does not exist (plugged in and powered?)")
    elif MAC:
        # macOS has no /dev/serial/by-id/; its /dev/tty.usbmodem<serial> names are already stable.
        report("OK", label, port)
    elif not port.startswith("/dev/serial/by-id/"):
        report("WARN", label, f"{port} works, but a /dev/serial/by-id/ path survives re-plugging")
    else:
        report("OK", label, f"{port} -> {Path(port).resolve()}")


def check_file(label: str, path: Path | None, hint: str) -> None:
    if path is None:
        return
    if path.is_file():
        report("OK", label, str(path))
    else:
        report("FAIL", label, f"{path} not found. {hint}")


def check_vr_config(cfg) -> None:
    import tomllib

    if not cfg.vr_config.is_file():
        report(
            "FAIL",
            "VR teleop config",
            f"{cfg.vr_config} not found (see shared/vr_teleop/README.md)",
        )
        return
    robot = tomllib.loads(cfg.vr_config.read_text()).get("robot", {})
    # The robot is described in setup.toml. Older VR configs repeat it: then it has to match.
    same = {
        "port": robot.get("port", cfg.robot_port) == cfg.robot_port,
        "id": robot.get("id", cfg.robot_id) == cfg.robot_id,
        "calibration_dir": "calibration_dir" not in robot
        or (REPO_ROOT / robot["calibration_dir"]).resolve() == cfg.calibration_dir.resolve(),
    }
    mismatches = [f"[robot] {key} = {robot[key]!r}" for key, ok in same.items() if not ok]
    if mismatches:
        report(
            "WARN",
            "VR teleop config",
            "differs from setup.toml (remove it): " + "; ".join(mismatches),
        )
    else:
        report("OK", "VR teleop config", str(cfg.vr_config))


def check_camera(cfg, name: str, seconds: float = 3.0) -> None:
    import cv2
    from lerobot.cameras.opencv import OpenCVCamera

    device = cfg.cameras[name]
    if not MAC and not Path(device).exists():
        report(
            "FAIL", f"camera {name}", f"{device} does not exist (plugged in? see ls /dev/v4l/by-id)"
        )
        return
    try:
        cam_cfg = camera_config(cfg, name)
    except ConfigError as e:
        report("FAIL", f"camera {name}", str(e))
        return
    # On macOS the format is chosen by the OS; show the OpenCV index the unique ID resolved to.
    fmt = f"index {cam_cfg.index_or_path}" if MAC else cam_cfg.fourcc
    cam = OpenCVCamera(cam_cfg)
    try:
        cam.connect()
        frame = cam.read()
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < seconds:
            frame = cam.read()  # blocking read: counts real new frames
            n += 1
        fps = n / (time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 (report any camera failure the same way)
        if MAC and isinstance(e, ConnectionError):  # could not open: usually no camera access
            hint = (
                " (macOS asks for camera access on the first run: allow it for your terminal and run"
                " again, or turn it on in System Settings > Privacy & Security > Camera)"
            )
        elif MAC and isinstance(e, TimeoutError):  # opened, but no frame within the warmup
            hint = " (a USB camera can be slow on its first start: run the check again; if it keeps failing, try another cable or port)"
        elif cam_cfg.fourcc == "MJPG":
            hint = ' (if this keeps happening, try fourcc = "YUYV", see setups/setup.example.toml)'
        else:
            hint = ""
        report("FAIL", f"camera {name}", f"{device} ({fmt}): {type(e).__name__}: {e}{hint}")
        return
    finally:
        if cam.is_connected:
            cam.disconnect()

    OUTPUTS.joinpath("check_setup").mkdir(parents=True, exist_ok=True)
    snapshot = OUTPUTS / "check_setup" / f"{name}.jpg"
    cv2.imwrite(str(snapshot), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    h, w = frame.shape[:2]
    detail = f"{w}x{h} {fmt}, measured {fps:.1f} fps, snapshot {snapshot.relative_to(REPO_ROOT)}"
    if (w, h) != (WIDTH, HEIGHT):
        report("FAIL", f"camera {name}", detail + f" (need {WIDTH}x{HEIGHT})")
    elif fps < FPS - 1:
        report(
            "WARN", f"camera {name}", detail + f" (below {FPS}: some recorded frames will repeat)"
        )
    else:
        report("OK", f"camera {name}", detail)


def check_software() -> None:
    lerobot_version = version("lerobot")
    major, minor = (int(x) for x in lerobot_version.split(".")[:2])
    report("OK" if (major, minor) >= (0, 7) else "FAIL", "LeRobot version", lerobot_version)
    try:
        import num2words  # noqa: F401
        import transformers  # noqa: F401

        report("OK", "SmolVLA dependencies", "transformers, num2words")
    except ImportError as e:
        report("FAIL", "SmolVLA dependencies", f"{e} (run: uv sync)")


def check_hub(cfg) -> None:
    from huggingface_hub import whoami

    try:
        info = whoami()
    except Exception:  # noqa: BLE001 (not logged in shows up as various errors)
        report(
            "WARN",
            "Hugging Face login",
            "not logged in: run `hf auth login` (token with write access)",
        )
        return
    orgs = [o.get("name") for o in info.get("orgs", [])]
    if cfg.hf_user in [info.get("name"), *orgs]:
        report("OK", "Hugging Face login", f"{info.get('name')}, can write to {cfg.hf_user}")
    else:
        report(
            "WARN",
            "Hugging Face login",
            f"logged in as {info.get('name')}, not a member of {cfg.hf_user}",
        )


def main() -> int:
    args = config_arg_parser(__doc__.splitlines()[0]).parse_args()
    try:
        cfg = load_config(args.setup)
    except ConfigError as e:
        report("FAIL", "config", str(e))
        return 1
    report("OK", "config", f"{cfg.path} (setup {cfg.setup!r}, teleop {cfg.teleop})")

    check_software()
    check_port("robot port", cfg.robot_port)
    check_file(
        "robot calibration",
        cfg.calibration_file,
        "Run lerobot-calibrate (see shared/vr_teleop/README.md).",
    )
    if cfg.teleop == "vr":
        check_vr_config(cfg)
    else:
        check_port("leader port", cfg.leader_port)
        check_file(
            "leader calibration",
            cfg.leader_calibration_file,
            "Run lerobot-calibrate for the leader arm.",
        )
    for name in cfg.cameras:
        check_camera(cfg, name)
    check_hub(cfg)

    counts = {s: sum(r[0] == s for r in results) for s in ("OK", "WARN", "FAIL")}
    print(f"\n{counts['OK']} ok, {counts['WARN']} warnings, {counts['FAIL']} failures")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
