"""solve.py and apply.py on a made-up session, through their command lines."""

import json
import sys

import apply
import numpy as np
import pytest
import solve
from _lerobot_io import ARM_JOINTS, MOTORS, load_calibration, middle_ticks, save_calibration
from _session import Session, detection_to_json
from common import load_config
from kinematics import Kinematics
from synthetic import make_session
from test_arm_monitor import calibration
from test_solver import overhead_views, pose_difference

SETUP = """
[setup]
name = "test_desk"
[robot]
port = "/dev/null/no-such-port"
id = "arm"
calibration_dir = "{root}/calibration"
[teleop]
type = "vr"
vr_config = "{root}/vr.toml"
[cameras]
top = "/dev/null/top"
wrist = "/dev/null/wrist"
[hub]
user = "nobody"
"""


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A setup folder, and a session collected on it whose zeros are 3, -4 and 5 degrees off."""
    root = tmp_path_factory.mktemp("setup")
    toml = root / "setup.toml"
    toml.write_text(SETUP.format(root=root))
    cfg = load_config(toml)
    save_calibration(cfg.calibration_file, calibration())
    made = make_session(36, seed=5, revisit=3)
    mp = pytest.MonkeyPatch()
    mp.setattr("_session.OUTPUTS", root / "outputs")
    session = Session.create(
        cfg,
        made.board.spec,
        calibration(),
        made.reference,
        made.size,
        extra={"top_image_size": [640, 480]},
    )
    mp.undo()
    top, made.T_base_top = overhead_views(made, tilt_deg=25.0, frames=len(made.views))
    for view, above in zip(made.views, top):
        session.add_view(
            {
                "name": view.name,
                "stage": "C",
                "ticks": dict(zip(MOTORS, [*view.ticks.tolist(), 2900.0])),
                "goal": dict(zip(MOTORS, [*view.goal.tolist(), 2900.0])),
                "wrist": detection_to_json(view.detection),
                "top": {"detection": detection_to_json(above), "corners": len(above)},
            }
        )
    return toml, cfg, session, made


def run(module, argv, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    code = module.main()
    return code, capsys.readouterr().out


def test_check_reports_and_writes_nothing(world, monkeypatch, capsys):
    toml, _cfg, session, _made = world
    before = sorted(p.name for p in session.folder.iterdir())
    code, out = run(
        solve, [session.folder, "--setup", toml, "--check", "--bootstrap", 20], monkeypatch, capsys
    )
    assert code == 0
    assert "kinematic check" in out and "present calibration, against the camera" in out
    assert "shoulder_lift" in out and "'shrink'" in out and "'extend'" in out
    assert "Overhead camera" in out and "focal length" in out and "px RMS\n  focal length" in out
    assert sorted(p.name for p in session.folder.iterdir()) == before


def test_solve_writes_report_solution_and_candidates(world, monkeypatch, capsys):
    toml, _cfg, session, made = world
    code, out = run(
        solve, [session.folder, "--setup", toml, "--bootstrap", 20], monkeypatch, capsys
    )
    assert code == 0 and "apply.py" in out
    for name in (
        "report.txt",
        "solution.json",
        "diagnostics.png",
        "candidate/shrink/arm.json",
        "candidate/extend/arm.json",
    ):
        assert (session.folder / name).is_file(), name
    solution = json.loads((session.folder / "solution.json").read_text())
    found = np.array([solution["zero_offsets_deg"][j] for j in ARM_JOINTS])
    assert np.abs(found - made.zero_error_deg).max() < 0.5
    assert solution["metrics"]["reference_vs_camera"]["tcp_mm"]["median"] > 3
    assert solution["metrics"]["fitted_vs_camera_held_out"]["tcp_mm"]["median"] < 3
    assert solution["metrics"]["repeatability"]["revisited_poses"] == 3
    shrink = load_calibration(session.folder / "candidate" / "shrink" / "arm.json")
    fitted = Kinematics.from_json(solution["kinematics"])
    middle = middle_ticks(shrink)
    assert all(abs(middle[j] - z) <= 0.25 for j, z in zip(ARM_JOINTS, fitted.joint_map.zero_ticks))
    assert "Joint zeros" in (session.folder / "report.txt").read_text()
    # the overhead camera: placed in the base frame through the sheet the arm's fit found
    rotation, distance = pose_difference(made.T_base_top, fitted.top_camera.T_base_camera)
    assert rotation < 0.6 and distance < 8.0
    assert abs(fitted.top_camera.intrinsics.K[0, 0] - 610.0) < 15
    assert fitted.top_camera.info["frames"] == len(made.views)


def test_apply_writes_the_kinematics_file_and_only_on_request_the_lerobot_file(
    world, monkeypatch, capsys
):
    toml, cfg, session, made = world
    if not (session.folder / "solution.json").is_file():
        run(solve, [session.folder, "--setup", toml, "--bootstrap", 0], monkeypatch, capsys)
    before = cfg.calibration_file.read_text()
    code, out = run(apply, [session.folder, "--setup", toml, "--yes"], monkeypatch, capsys)
    assert code == 0 and cfg.calibration_file.read_text() == before, "LeRobot's file is left alone"
    kin = Kinematics.for_setup(cfg)
    assert kin.calibrated and kin.intrinsics is not None and kin.info["views"] > 30
    assert kin.top_camera is not None and kin.top_camera.T_base_camera[2, 3] > 0.3
    ticks = made.views[0].ticks
    assert np.abs(np.degrees(kin.angles(ticks) - made.truth.angles(ticks))).max() < 0.5

    # a second solve now starts from the applied file: it finds next to nothing left to correct
    code, out = run(
        solve, [session.folder, "--setup", toml, "--check", "--bootstrap", 0], monkeypatch, capsys
    )
    assert code == 0 and "taken from" not in out
    zeros = out[out.index("Joint zeros") : out.index("Tool point")]
    again = [float(line.split()[1].rstrip("°")) for line in zeros.splitlines() if "->" in line]
    assert len(again) == 3 and max(abs(a) for a in again) < 0.05

    code, out = run(
        apply,
        [session.folder, "--setup", toml, "--lerobot-json", "shrink", "--yes"],
        monkeypatch,
        capsys,
    )
    assert code == 0 and "NOT written" in out and "could not ask them" in out
    assert load_calibration(cfg.calibration_file) == load_calibration(
        session.folder / "candidate" / "shrink" / "arm.json"
    )


def test_refusals(world, monkeypatch, capsys, tmp_path):
    toml, _cfg, session, _made = world
    code, out = run(solve, [tmp_path, "--check"], monkeypatch, capsys)
    assert code == 1 and "not a calibration session" in out
    with pytest.raises(SystemExit):
        run(apply, [session.folder, "--setup", toml, "--write-eeprom"], monkeypatch, capsys)
