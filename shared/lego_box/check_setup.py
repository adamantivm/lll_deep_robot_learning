"""Check a personal lego_box setup before recording: config, ports, calibration, cameras, Hub login.

Never talks to the motors, so it is safe to run at any time:
    python shared/lego_box/check_setup.py --config playground/<you>/lego_box.toml

Camera snapshots are saved to outputs/lego_box/check/ so you can see what each camera sees.
"""

from __future__ import annotations

import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FPS,
    HEIGHT,
    OUTPUTS,
    WIDTH,
    ConfigError,
    camera_configs,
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
        report("FAIL", "VR teleop config", f"{cfg.vr_config} not found (see shared/vr_teleop/README.md)")
        return
    robot = tomllib.loads(cfg.vr_config.read_text()).get("robot", {})
    mismatches = [
        f"{key}: {robot.get(key)!r} vs {ours!r}"
        for key, ours in (("port", cfg.robot_port), ("id", cfg.robot_id))
        if robot.get(key) != ours
    ]
    if mismatches:
        report("WARN", "VR teleop config", "differs from lego_box.toml: " + "; ".join(mismatches))
    else:
        report("OK", "VR teleop config", f"{cfg.vr_config} (same robot port and id)")


def check_camera(name: str, cam_cfg, seconds: float = 3.0) -> None:
    import cv2
    from lerobot.cameras.opencv import OpenCVCamera

    device = str(cam_cfg.index_or_path)
    if not Path(device).exists():
        report("FAIL", f"camera {name}", f"{device} does not exist (plugged in? see ls /dev/v4l/by-id)")
        return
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
        hint = " (if this keeps happening, try fourcc = \"YUYV\", see config.example.toml)" if cam_cfg.fourcc == "MJPG" else ""
        report("FAIL", f"camera {name}", f"{device} ({cam_cfg.fourcc}): {type(e).__name__}: {e}{hint}")
        return
    finally:
        if cam.is_connected:
            cam.disconnect()

    OUTPUTS.joinpath("check").mkdir(parents=True, exist_ok=True)
    snapshot = OUTPUTS / "check" / f"{name}.jpg"
    cv2.imwrite(str(snapshot), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    h, w = frame.shape[:2]
    detail = f"{w}x{h} {cam_cfg.fourcc}, measured {fps:.1f} fps, snapshot {snapshot.relative_to(OUTPUTS.parents[1])}"
    if (w, h) != (WIDTH, HEIGHT):
        report("FAIL", f"camera {name}", detail + f" (need {WIDTH}x{HEIGHT})")
    elif fps < FPS - 1:
        report("WARN", f"camera {name}", detail + f" (below {FPS}: some recorded frames will repeat)")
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
        report("WARN", "Hugging Face login", "not logged in: run `hf auth login` (token with write access)")
        return
    orgs = [o.get("name") for o in info.get("orgs", [])]
    if cfg.hf_user in [info.get("name"), *orgs]:
        report("OK", "Hugging Face login", f"{info.get('name')}, can write to {cfg.hf_user}")
    else:
        report("WARN", "Hugging Face login", f"logged in as {info.get('name')}, not a member of {cfg.hf_user}")


def main() -> int:
    args = config_arg_parser(__doc__.splitlines()[0]).parse_args()
    try:
        cfg = load_config(args.config)
    except ConfigError as e:
        report("FAIL", "config", str(e))
        return 1
    report("OK", "config", f"{cfg.path} (setup {cfg.setup!r}, teleop {cfg.teleop})")

    check_software()
    check_port("robot port", cfg.robot_port)
    check_file("robot calibration", cfg.calibration_file, "Run lerobot-calibrate (see shared/vr_teleop/README.md).")
    if cfg.teleop == "vr":
        check_vr_config(cfg)
    else:
        check_port("leader port", cfg.leader_port)
        check_file("leader calibration", cfg.leader_calibration_file, "Run lerobot-calibrate for the leader arm.")
    for name, cam_cfg in camera_configs(cfg).items():
        check_camera(name, cam_cfg)
    check_hub(cfg)

    counts = {s: sum(r[0] == s for r in results) for s in ("OK", "WARN", "FAIL")}
    print(f"\n{counts['OK']} ok, {counts['WARN']} warnings, {counts['FAIL']} failures")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
