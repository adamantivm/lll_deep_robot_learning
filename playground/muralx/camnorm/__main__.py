"""camnorm command line. Run from playground/muralx:  python -m camnorm <command> --help"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = REPO / "outputs" / "camnorm"


def _profile(arg: str | None, calib=None):
    from .profile import Profile

    if arg:
        return Profile.load(arg)
    if calib is None:
        raise SystemExit("--profile is required")
    return Profile.load(f"{calib.profile_name}_v{calib.profile_version}")


def cmd_sheet(a):
    from . import board as B
    from . import robot_model as rm
    from .spec import BoardSpec, CardSpec, from_dict, read_toml

    p = read_toml(a.params) if a.params else {}
    board, card = from_dict(BoardSpec, p.get("board")), from_dict(CardSpec, p.get("card"))
    fp, z = rm.base_footprint_mm()
    tpl = B.default_template(board, fp, z)
    sheet, _ = B.render_sheet(board, card, tpl, fp)
    out = Path(a.out)
    B.save_sheet_pdf(sheet, tpl.paper_mm, out)
    print(f"wrote {out}: print on A3 at 100% (no 'fit to page'); check the 100 mm scale bar with a ruler")


def cmd_capture(a):
    from . import capture as C

    print("This reads joint positions from the arm and never moves it. Before continuing, make sure the arm is\n"
          "clear, powered, and its torque is OFF so you can pose it by hand.")
    if input("Arm clear and powered as expected? [y/N] ").strip().lower() != "y":
        raise SystemExit("stopped")
    joints = C.ManualJoints() if a.no_robot else C.JointReader(a.port, a.robot_id)
    wrist_pose = None
    if a.profile:
        wrist_pose = _profile(a.profile).wrist_pose
    try:
        C.capture(a.out, a.rig, a.top, a.wrist, joints, lock=not a.no_lock, profile_wrist_pose=wrist_pose)
    finally:
        joints.close()


def cmd_profile_create(a):
    from . import profile as P
    from .folder import CaptureFolder
    from .spec import read_toml

    params = read_toml(a.params)
    prof, top, wrist = P.create(CaptureFolder(a.capture), params)
    out = Path(a.out) if a.out else P.PROFILES_DIR / prof.id
    if (out / "profile.json").exists() and not a.overwrite:
        raise SystemExit(f"{out} exists; profiles are frozen. Bump `version` in the params instead")
    prof.save(out, top, wrist)
    print(f"profile {prof.id} ({prof.hash}) written to {out}")


def cmd_calibrate(a):
    from . import calibration as C
    from .folder import CaptureFolder

    prof = _profile(a.profile)
    out = Path(a.out) if a.out else OUT / "calibrations" / f"{CaptureFolder(a.capture).meta['rig']}_{prof.id}.json"
    calib = C.calibrate(CaptureFolder(a.capture), prof, out, allow_unlocked=a.allow_unlocked)
    print(json.dumps(calib.acceptance, indent=1))
    print(f"calibration written to {out}; check images in {out.with_suffix('.check')}")


def cmd_view(a):
    from . import viewer
    from .calibration import RigCalibration
    from .folder import CaptureFolder, read_rgb
    from .pipeline import Pipeline
    from .profile import Profile

    calib = RigCalibration.load(a.calibration)
    prof = _profile(a.profile, calib)
    calib.check_profile(prof)
    pipe = Pipeline(prof, calib)
    refs = dict(zip(("top", "wrist"), Profile.reference_images(getattr(prof, "_dir", ""))))
    out = Path(a.out)
    if a.dataset:
        paths = viewer.view_episode(pipe, a.dataset, a.episode, out, overlay=not a.no_overlay,
                                    html_frames=a.html_frames, video=not a.no_video, references=refs)
        for k, p in paths.items():
            print(f"{k}: {p}")
        return
    if a.image:
        frames = {a.camera: read_rgb(a.image)}
    elif a.capture:
        f = CaptureFolder(a.capture)
        frames = {"top": f.sheet("top"), "wrist": f.sheet("wrist")}
    else:
        from .session import grab

        frames = {cam: grab(calib.devices[cam], tuple(calib.raw_size)) for cam in ("top", "wrist")}
    p = viewer.write_png(out / "stages.png", viewer.frame_grid(pipe, frames, not a.no_overlay, refs))
    print(f"stages: {p}")


def cmd_render(a):
    from . import render as R
    from .calibration import RigCalibration

    stamp = R.read_stamp(a.raw) or {}
    path = a.calibration or stamp.get("calibration")
    if not path:
        raise SystemExit("--calibration is required (the dataset has no session stamp)")
    calib = RigCalibration.load(path)
    R.render(a.raw, a.out, _profile(a.profile, calib), calib, force=a.force)
    print(f"normalized dataset: {a.out}")


def cmd_train(a):
    from . import train as T

    args = a.lerobot_args[1:] if a.lerobot_args[:1] == ["--"] else a.lerobot_args
    for p in T.train(args, profile_dir=a.profile):
        print(f"patched {p}")


def cmd_session(a):
    from . import session as S

    if a.action == "start":
        r = S.start(a.calibration, a.profile, check_drift=not a.no_drift_check)
        print(json.dumps(r, indent=1))
    else:
        print(json.dumps(S.stamp(a.dataset), indent=1))


def cmd_record_policy(a):
    """lerobot-record with a camnorm checkpoint: the session's calibration feeds the checkpoint's camnorm step."""
    from . import session as S

    s = S.current()
    env = dict(os.environ, CAMNORM_CALIBRATION=s["calibration"])
    env["PYTHONPATH"] = os.pathsep.join([str(HERE.parent), env.get("PYTHONPATH", "")])
    args = a.lerobot_args[1:] if a.lerobot_args[:1] == ["--"] else a.lerobot_args
    print(f"rig {s['rig']}, calibration {s['calibration_hash']}")
    raise SystemExit(subprocess.call([sys.executable, "-m", "lerobot.scripts.lerobot_record", *args], env=env))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m camnorm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("sheet", help="print-ready calibration sheet (PDF)")
    p.add_argument("--out", default=str(OUT / "sheet.pdf"))
    p.add_argument("--params", help="profile params toml (board/card sizes)")
    p.set_defaults(fn=cmd_sheet)

    p = sub.add_parser("capture", help="interactive capture of a calibration folder on a real rig")
    p.add_argument("--out", required=True)
    p.add_argument("--rig", required=True, help="rig name, e.g. muralx_desk")
    p.add_argument("--top", required=True, help="overhead camera, e.g. /dev/v4l/by-id/...-video-index0")
    p.add_argument("--wrist", required=True)
    p.add_argument("--port", help="follower serial port (/dev/serial/by-id/...)")
    p.add_argument("--robot-id", help="LeRobot calibration id of the follower")
    p.add_argument("--no-robot", action="store_true", help="type joint readings by hand")
    p.add_argument("--no-lock", action="store_true", help="do not lock camera controls")
    p.add_argument("--profile", help="profile to show the wrist pose of")
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("profile", help="create the frozen profile from the reference rig's capture")
    p.add_argument("action", choices=["create"])
    p.add_argument("--capture", required=True)
    p.add_argument("--params", default=str(HERE / "params.example.toml"))
    p.add_argument("--out")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_profile_create)

    p = sub.add_parser("calibrate", help="calibrate a rig against a profile")
    p.add_argument("--capture", required=True)
    p.add_argument("--profile", required=True, help="profile id (camnorm/profiles/<id>) or folder")
    p.add_argument("--out")
    p.add_argument("--allow-unlocked", action="store_true")
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("view", help="every pipeline stage side by side (PNG / episode MP4 + HTML)")
    p.add_argument("--calibration", required=True)
    p.add_argument("--profile")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--image", help="a raw frame (PNG/JPG); with --camera")
    src.add_argument("--capture", help="a capture folder (shows its sheet frames)")
    src.add_argument("--dataset", help="a raw LeRobot dataset root; with --episode")
    p.add_argument("--camera", default="top", choices=["top", "wrist"])
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--html-frames", type=int, default=60)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--no-overlay", action="store_true", help="show greyed pixels as grey instead of tinted")
    p.add_argument("--out", default=str(OUT / "view"))
    p.set_defaults(fn=cmd_view)

    p = sub.add_parser("render", help="normalized copy of a raw dataset")
    p.add_argument("--raw", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--calibration", help="defaults to the one in the dataset's session stamp")
    p.add_argument("--profile")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("train", help="lerobot-train on normalized data, then patch checkpoints")
    p.add_argument("--profile", help="profile folder (default: camnorm/profiles/<id from the data>)")
    p.add_argument("lerobot_args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("session", help="start a recording session / stamp a recorded raw dataset")
    p.add_argument("action", choices=["start", "stamp"])
    p.add_argument("dataset", nargs="?")
    p.add_argument("--calibration")
    p.add_argument("--profile")
    p.add_argument("--no-drift-check", action="store_true")
    p.set_defaults(fn=cmd_session)

    p = sub.add_parser("record-policy", help="lerobot-record driven by a camnorm checkpoint (uses the session)")
    p.add_argument("lerobot_args", nargs=argparse.REMAINDER)
    p.set_defaults(fn=cmd_record_policy)

    a = ap.parse_args(argv)
    if a.cmd == "session" and a.action == "start" and not a.calibration:
        ap.error("session start needs --calibration")
    if a.cmd == "session" and a.action == "stamp" and not a.dataset:
        ap.error("session stamp needs the dataset root")
    if a.cmd == "capture" and not a.no_robot and not (a.port and a.robot_id):
        ap.error("capture needs --port and --robot-id (or --no-robot)")
    a.fn(a)


if __name__ == "__main__":
    main()
