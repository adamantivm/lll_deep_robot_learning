"""The command line, the session drift check and camera-control parsing (no hardware)."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from camnorm import camera_lock
from camnorm.__main__ import main

from .sim_scene import START_Q, WRIST_Q, SimRig

HERE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cli_world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cli")
    ref, b = SimRig("ref"), SimRig("rig_b", top_pos_mm=(540.0, 30.0, 610.0), top_target_mm=(165.0, 10.0, 0.0),
                                   top_roll_deg=-2.0, desk_seed=3)
    ref.write_capture(tmp / "ref_cap", WRIST_Q, known_intrinsics=True)
    b.write_capture(tmp / "b_cap", WRIST_Q, known_intrinsics=True)
    main(["profile", "create", "--capture", str(tmp / "ref_cap"), "--params", str(HERE / "params.example.toml"),
          "--out", str(tmp / "prof")])
    main(["calibrate", "--capture", str(tmp / "b_cap"), "--profile", str(tmp / "prof"), "--out",
          str(tmp / "b.json")])
    return tmp, ref, b


def test_example_params_make_a_profile(cli_world):
    tmp, *_ = cli_world
    prof = json.loads((tmp / "prof" / "profile.json").read_text())
    assert prof["name"] == "lego_box" and prof["version"] == 1
    assert (tmp / "prof" / "reference_top.png").exists()


def test_profile_is_frozen(cli_world):
    tmp, *_ = cli_world
    with pytest.raises(SystemExit, match="frozen"):
        main(["profile", "create", "--capture", str(tmp / "ref_cap"), "--params",
              str(HERE / "params.example.toml"), "--out", str(tmp / "prof")])


def test_view_capture_writes_stage_png(cli_world):
    tmp, *_ = cli_world
    main(["view", "--calibration", str(tmp / "b.json"), "--profile", str(tmp / "prof"), "--capture",
          str(tmp / "b_cap"), "--out", str(tmp / "view")])
    assert (tmp / "view" / "stages.png").stat().st_size > 10_000


def test_view_single_image(cli_world):
    tmp, *_ = cli_world
    main(["view", "--calibration", str(tmp / "b.json"), "--profile", str(tmp / "prof"), "--image",
          str(tmp / "b_cap" / "sheet_wrist.png"), "--camera", "wrist", "--out", str(tmp / "view1")])
    assert (tmp / "view1" / "stages.png").exists()


def test_sheet_pdf(tmp_path):
    main(["sheet", "--out", str(tmp_path / "sheet.pdf")])
    assert (tmp_path / "sheet.pdf").read_bytes()[:4] == b"%PDF"


def test_drift_check_flags_a_moved_camera(cli_world):
    from camnorm.calibration import RigCalibration
    from camnorm.pipeline import Pipeline
    from camnorm.profile import Profile
    from camnorm.session import drift

    tmp, _, b = cli_world
    pipe = Pipeline(Profile.load(tmp / "prof"), RigCalibration.load(tmp / "b.json"))
    still = drift(pipe, b.top(START_Q, tex=b.tex_clear))
    assert still["shift_px"] < 0.5
    bumped = SimRig("rig_b", top_pos_mm=(540.0, 30.0 + 25.0, 610.0), top_target_mm=(165.0, 10.0 + 25.0, 0.0),
                    top_roll_deg=-2.0, desk_seed=3)
    moved = drift(pipe, bumped.top(START_Q, tex=bumped.tex_clear))
    assert moved["shift_px"] > 2.0


def test_stamp_needs_a_dataset(tmp_path):
    from camnorm import session
    from camnorm.measure import CalibrationError

    with pytest.raises(CalibrationError, match="not a LeRobot dataset"):
        session.stamp(tmp_path, {"rig": "r", "calibration": "c", "calibration_hash": "h", "for_profile": "p",
                                 "for_profile_hash": "x"})


V4L2_OUT = """
User Controls

                     brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=3
                           gain 0x00980913 (int)    : min=0 max=100 step=1 default=0 value=17
        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
      white_balance_temperature 0x0098091a (int)    : min=2800 max=6500 step=1 default=4600 value=4210 flags=inactive

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
         exposure_time_absolute 0x009a0902 (int)    : min=1 max=5000 step=1 default=157 value=312 flags=inactive
"""


def test_read_controls_parses_v4l2_ctl(monkeypatch):
    monkeypatch.setattr(camera_lock, "_v4l2", lambda *a: V4L2_OUT)
    c = camera_lock.read_controls("/dev/video0")
    assert c == {"brightness": 3, "gain": 17, "white_balance_automatic": 1, "white_balance_temperature": 4210,
                 "auto_exposure": 3, "exposure_time_absolute": 312}


def test_lock_switches_autos_off_and_records_values(monkeypatch):
    state = camera_lock.read_controls.__wrapped__ if hasattr(camera_lock.read_controls, "__wrapped__") else None
    vals = {"brightness": 3, "gain": 17, "white_balance_automatic": 1, "white_balance_temperature": 4210,
            "auto_exposure": 3, "exposure_time_absolute": 312}
    monkeypatch.setattr(camera_lock, "read_controls", lambda dev: dict(vals))
    monkeypatch.setattr(camera_lock, "_set", lambda dev, k, v: vals.__setitem__(k, v))
    controls, unlocked = camera_lock.lock("/dev/video0")
    assert controls["auto_exposure"] == 1 and controls["white_balance_automatic"] == 0
    assert controls["exposure_time_absolute"] == 312 and controls["white_balance_temperature"] == 4210
    assert unlocked == ["focus_automatic_continuous"]  # this camera has no autofocus control
    assert camera_lock.apply("/dev/video0", controls) == []


def test_cli_help_runs():
    r = subprocess.run(["python", "-m", "camnorm", "--help"], cwd=HERE.parent, capture_output=True, text=True)
    assert r.returncode == 0 and "record-policy" in r.stdout
