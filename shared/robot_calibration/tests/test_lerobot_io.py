import json

import numpy as np
import pytest
from _lerobot_io import (
    ARM_JOINTS,
    MOTORS,
    candidate,
    differences,
    format_impact,
    impact,
    lerobot_degrees,
    load_calibration,
    middle_ticks,
    save_calibration,
)
from conftest import REPO_ROOT
from kinematics import JointMap, lerobot_degrees_to_ticks
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

# Jon's follower as its servos hold it.
RANGES = {
    "shoulder_pan": (-1397, 616, 3342),
    "shoulder_lift": (1839, 907, 3240),
    "elbow_flex": (1792, 916, 3111),
    "wrist_flex": (1789, 756, 3084),
    "wrist_roll": (-1943, 151, 3946),
    "gripper": (1372, 2038, 3511),
}
REST_POSE = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": -103.0,
    "elbow_flex.pos": 92.0,
    "wrist_flex.pos": -105.0,
    "wrist_roll.pos": 0.0,
}


def calibration():
    return {
        m: MotorCalibration(id=i + 1, drive_mode=0, homing_offset=h, range_min=lo, range_max=hi)
        for i, (m, (h, lo, hi)) in enumerate(RANGES.items())
    }


def lerobot_bus(cal):
    """LeRobot's own bus, never connected: only its tick <-> degree arithmetic is used."""
    motors = {
        m: Motor(
            i + 1, "sts3215", MotorNormMode.RANGE_0_100 if m == "gripper" else MotorNormMode.DEGREES
        )
        for i, m in enumerate(MOTORS)
    }
    return SerialMotorsBus("/dev/null", motors, calibration=cal)


def test_file_round_trip_is_lerobots_format(tmp_path):
    path = tmp_path / "robots" / "so_follower" / "arm.json"
    save_calibration(path, calibration())
    assert load_calibration(path) == calibration()
    raw = json.loads(path.read_text())
    assert list(raw) == list(MOTORS)
    assert raw["shoulder_pan"] == {
        "id": 1,
        "drive_mode": 0,
        "homing_offset": -1397,
        "range_min": 616,
        "range_max": 3342,
    }


def test_tracked_setup_files_load():
    for path in (REPO_ROOT / "setups").glob("*/calibration/*/*/*.json"):
        assert set(load_calibration(path)) == set(MOTORS), path


def test_degrees_agree_with_lerobot():
    cal, bus = calibration(), lerobot_bus(calibration())
    ticks = {
        "shoulder_pan": 1813,
        "shoulder_lift": 912,
        "elbow_flex": 3109,
        "wrist_flex": 910,
        "wrist_roll": 1829,
        "gripper": 2059,
    }
    theirs = bus._normalize({i + 1: ticks[m] for i, m in enumerate(MOTORS)})
    ours = lerobot_degrees(cal, ticks)
    assert all(np.isclose(ours[m], theirs[i + 1]) for i, m in enumerate(MOTORS))
    back = lerobot_degrees_to_ticks(cal, {f"{j}.pos": ours[j] for j in ARM_JOINTS})
    assert np.allclose(back, [ticks[j] for j in ARM_JOINTS])
    # and the way back, as LeRobot sends a goal (it truncates to whole ticks)
    goal = bus._unnormalize({i + 1: ours[m] for i, m in enumerate(MOTORS)})
    assert all(abs(goal[i + 1] - ticks[m]) <= 1 for i, m in enumerate(MOTORS))


@pytest.mark.parametrize("limits", ["shrink", "extend"])
def test_candidate_puts_lerobot_zero_on_the_fitted_zero(limits):
    cal = calibration()
    zeros = {
        "shoulder_pan": 1979.0,
        "shoulder_lift": 2041.9,
        "elbow_flex": 2056.3,
        "wrist_flex": 1976.75,
        "wrist_roll": 2048.5,
    }
    new = candidate(cal, zeros, limits)
    assert new["gripper"] == cal["gripper"] and new["shoulder_pan"] == cal["shoulder_pan"]
    assert all(new[m].homing_offset == cal[m].homing_offset for m in MOTORS)
    middle = middle_ticks(new)
    assert all(abs(middle[j] - zeros[j]) <= 0.25 for j in ARM_JOINTS)
    for j in ARM_JOINTS:
        if limits == "shrink":
            assert cal[j].range_min <= new[j].range_min and new[j].range_max <= cal[j].range_max
            assert new[j].range_min == cal[j].range_min or new[j].range_max == cal[j].range_max
        else:
            assert new[j].range_min <= cal[j].range_min and cal[j].range_max <= new[j].range_max
    # With the candidate loaded, LeRobot's degrees are the model's angles (to its 4095-vs-4096 scale).
    bus, joint_map = lerobot_bus(new), JointMap(np.array([zeros[j] for j in ARM_JOINTS]))
    ticks = np.array([1813, 1500, 2600, 1200, 1829.0])
    theirs = bus._normalize({i + 1: int(t) for i, t in enumerate(ticks)})
    ours = np.degrees(joint_map.angles(ticks))
    assert np.abs(np.array([theirs[i + 1] for i in range(5)]) - ours).max() < 0.05


def test_candidate_refuses_a_range_the_servo_cannot_hold():
    cal = calibration()
    with pytest.raises(ValueError, match="outside 0..4095"):
        candidate(cal, {"wrist_roll": 2300.0}, "extend")  # 151..3946 around 2300 needs 4449
    with pytest.raises(ValueError, match="shrink"):
        candidate(cal, {}, "widen")


def test_impact_reports_shift_lost_travel_and_the_rest_pose():
    cal = calibration()
    zeros = {
        "shoulder_lift": 2041.5,
        "wrist_flex": 1976.0,
    }  # lift zero 32 ticks lower, wrist 56 higher
    shrunk = {r["joint"]: r for r in impact(cal, candidate(cal, zeros, "shrink"), REST_POSE)}
    lift, wrist = shrunk["shoulder_lift"], shrunk["wrist_flex"]
    assert np.isclose(lift["shift_deg"], 32 * 360 / 4095) and lift["new"] == (907, 3176)
    assert np.isclose(lift["lost_high_deg"], 64 * 360 / 4096) and lift["lost_low_deg"] == 0
    assert wrist["new"] == (868, 3084) and np.isclose(wrist["lost_low_deg"], 112 * 360 / 4096)
    assert "outside the new limits" in wrist["rest"]  # -105 deg is past the pulled-in limit
    assert shrunk["shoulder_pan"]["shift_deg"] == 0 and shrunk["shoulder_pan"]["rest"] == "ok"
    extended = {r["joint"]: r for r in impact(cal, candidate(cal, zeros, "extend"), REST_POSE)}
    assert extended["wrist_flex"]["new"] == (756, 3196) and np.isclose(
        extended["wrist_flex"]["past_high_deg"], 112 * 360 / 4096
    )
    assert (
        extended["wrist_flex"]["lost_low_deg"] == 0 and "end stop" in extended["wrist_flex"]["rest"]
    )
    text = format_impact(list(shrunk.values()))
    assert "wrist_flex" in text and "(same)" in text and len(text.splitlines()) == 6


def test_differences_names_what_lerobot_would_object_to():
    a, b = calibration(), calibration()
    assert differences(a, b) == []
    b["elbow_flex"] = MotorCalibration(
        id=3, drive_mode=0, homing_offset=1792, range_min=916, range_max=3100
    )
    del b["gripper"]
    found = differences(a, b)
    assert (
        any("elbow_flex.range_max" in f for f in found)
        and any("gripper" in f for f in found)
        and len(found) == 2
    )
