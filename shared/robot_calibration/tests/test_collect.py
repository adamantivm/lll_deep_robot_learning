"""The whole autonomous run against simulated servos and a simulated wrist camera."""

from types import SimpleNamespace

import collect
import numpy as np
import pytest
from _arm import Arm, rest_ticks
from _board import Board, predict_detection
from _cameras import Frame
from _lerobot_io import DEG_PER_TICK
from _monitor import Monitor, Stop
from _planner import first_pass, sheet_pose
from _routine import Estimate, go_home
from _session import Session
from _solver import sheet_yaw
from fake_bus import FakeBus, FakeClock
from kinematics import CameraIntrinsics, JointMap, Kinematics, invert, model, pose_matrix
from test_arm_monitor import REST, Keys, calibration

SPEED = 30.0


class FakeStream:
    """A wrist camera that sees the target from wherever the simulated arm really is."""

    def __init__(self, bus, truth: Kinematics, board, T_base_board, noise=0.15, fps=30.0, seed=0):
        self.bus, self.truth, self.board, self.T_base_board = bus, truth, board, T_base_board
        self.noise, self.fps, self.rng = noise, fps, np.random.default_rng(seed)
        self.camera = SimpleNamespace(name="wrist")
        self._frame = None
        self.blind = False

    def latest(self) -> Frame:
        number = int(self.bus.time * self.fps) + 1
        if self._frame is None or self._frame.number != number:
            T_camera_board = (
                invert(self.truth.camera_pose(self.bus.present[:5])) @ self.T_base_board
            )
            seen = predict_detection(self.board, self.truth.intrinsics, T_camera_board)
            if self.blind:
                seen = predict_detection(
                    self.board, self.truth.intrinsics, pose_matrix([0, 0, 0, 0, 0, -1.0])
                )
            seen.corners = seen.corners + self.rng.normal(0, self.noise, seen.corners.shape)
            seen.marker_corners = seen.marker_corners + self.rng.normal(
                0, self.noise, seen.marker_corners.shape
            )
            self._frame = Frame(number, np.zeros((48, 64, 3), np.uint8), seen)
        return self._frame

    def wait_for_frame(self, timeout=5.0) -> Frame:
        return self.latest()


def make_run(
    tmp_path, monkeypatch, zero_error_deg, claims_calibrated=False, key=None, until="C", poses=14
):
    monkeypatch.setattr("_session.OUTPUTS", tmp_path)
    monkeypatch.setattr(collect, "say", lambda text: None)
    monkeypatch.setitem(collect.POSES, "A", 8)
    monkeypatch.setitem(collect.POSES, "B", 8)
    cal, board = calibration(), Board()
    assumed = Kinematics.from_lerobot(cal)
    assumed.calibrated = claims_calibrated
    truth = Kinematics(
        JointMap(assumed.joint_map.zero_ticks.copy()).shifted(-np.array(zero_error_deg, float)),
        model().T_gripper_camera @ pose_matrix([0.015, -0.01, 0.02, 0.0015, -0.001, 0.001]),
        CameraIntrinsics(
            (640, 480),
            np.array([[425.0, 0, 325.0], [0, 422.0, 236.0], [0, 0, 1]]),
            np.array([0.08, -0.15, 0.001, -0.0008]),
        ),
        calibrated=True,
    )
    T_base_board = sheet_pose(board, 0.004, 0.006, 2.0)
    bus = FakeBus(cal, REST, truth.joint_map, torque=True)
    arm = Arm(bus, cal)
    arm.start()
    clock = FakeClock()
    monitor = Monitor(arm, assumed.joint_map, key=key, clock=clock, sleep=clock.sleep)
    # the pages as joined by hand: the FAR one a little off where the marks put it
    wrist = FakeStream(bus, truth, board.moved((0.001, -0.0007, 0.004)), T_base_board)

    error = 2.5 if claims_calibrated else 12.0
    estimate = Estimate(assumed, sheet_pose(board), error)
    stages = ["C"] if claims_calibrated else ["A", "B", "C"]
    planner = estimate.planner(cal, board, seed=0)
    hub = planner.first_look(first_pass(error), planner.sample(first_pass(error), 120))
    first = stages[0]
    legs, _ = collect.plan_stage(
        planner,
        collect.stage_settings(first, error),
        collect.POSES.get(first, poses),
        hub.q,
        hub.q,
        first,
        near=hub,
    )
    rest = rest_ticks(cal, REST)
    cfg = SimpleNamespace(setup="test_desk", robot_id="arm")
    session = Session.create(
        cfg, board.spec, cal, assumed, (640, 480), extra={"estimate": estimate.to_json()}
    )
    args = SimpleNamespace(
        speed=SPEED,
        initial_speed=min(SPEED, 6.0),
        poses=poses,
        revisit=2,
        until=until,
        pause=False,
        keep_torque=False,
        seed=0,
    )
    run = collect.Run(
        args, cfg, session, board, cal, estimate, monitor, wrist, None, hub, legs, rest, stages
    )
    return SimpleNamespace(
        run=run,
        bus=bus,
        arm=arm,
        monitor=monitor,
        truth=truth,
        session=session,
        rest=rest,
        cal=cal,
        board=board,
        wrist=wrist,
        T_base_board=T_base_board,
    )


def lowest_tip_mm(rig) -> float:
    """How close the real fixed-jaw tip came to the table over everything the arm did."""
    return float(rig.truth.tip(np.array(rig.monitor.log.ticks)[:, :5])[:, 2].min() * 1e3)


def test_new_arm_is_calibrated_from_rest_to_rest_without_touching_anything(tmp_path, monkeypatch):
    zero_error = (0.0, 6.0, -7.0, 8.0, 0.0)  # what the LeRobot file gets wrong, in degrees
    rig = make_run(tmp_path, monkeypatch, zero_error)
    rig.run.go()

    assert not rig.bus.torque.any(), "released at the end"
    assert np.abs(rig.bus.present - rig.rest).max() <= 2, "back in its rest pose"
    assert lowest_tip_mm(rig) > 20, (
        "the jaw tip stayed clear of the table although the zeros were 6-8 degrees off"
    )

    records = rig.session.records()
    stages = [r["stage"] for r in records]
    assert stages.count("wiggle") == 10 and {"hub", "A", "B", "C", "revisit"} <= set(stages)
    assert all(r["tip_height_mm"] is None or r["tip_height_mm"] > 20 for r in records)

    learned = rig.run.estimate
    ticks = np.array([2000.0, 1700, 2300, 2500, 1500])
    off = np.degrees(learned.kinematics.joint_map.angles(ticks) - rig.truth.joint_map.angles(ticks))
    # The sheet is taken to lie square to the robot, so the pan zero follows the way it was turned.
    off[0] -= np.degrees(sheet_yaw(rig.T_base_board))
    assert np.abs(off).max() < 0.8, f"zeros not learned: still {off} degrees off"
    assert learned.error_deg <= 3.0
    assert rig.session.meta["estimate"]["error_deg"] == learned.error_deg

    goal_rate = np.abs(np.diff(np.array(rig.monitor.log.goal), axis=0)).max() * DEG_PER_TICK
    assert goal_rate <= SPEED * rig.monitor.settings.period + 1.01 * DEG_PER_TICK, (
        "never faster than --speed"
    )
    assert len(rig.session.views()) == len(records)


def test_zeros_that_stay_uncertain_mean_more_high_poses_and_then_home(tmp_path, monkeypatch):
    """A first fit that does not pin the zeros down sends the arm round the high poses again,
    aimed with what it learnt; when that never becomes good enough the arm is brought home."""
    monkeypatch.setattr(collect, "READY_DEG", 0.5)  # more than any fit can promise
    rig = make_run(tmp_path, monkeypatch, (0.0, 6.0, -7.0, 8.0, 0.0))
    with pytest.raises(Stop) as stop:
        rig.run.go()
    assert stop.value.reason == "fit"
    assert not rig.bus.torque.any() and np.abs(rig.bus.present - rig.rest).max() <= 2, "at rest"
    records = rig.session.records()
    names = [r["name"] for r in records if r["stage"] == "A"]
    assert len(names) == len(set(names)) == 8 * collect.MAX_ROUNDS, "three rounds, no name twice"
    assert {r["stage"] for r in records} == {"hub", "wiggle", "A"}, "it never went lower"
    assert lowest_tip_mm(rig) > 20


def test_going_home_retraces_the_way_when_no_straight_line_up_is_safe(tmp_path, monkeypatch):
    import _planner

    rig = make_run(tmp_path, monkeypatch, (0.0, 3.0, -4.0, 5.0, 0.0), until="A")
    monkeypatch.setattr(collect.Run, "home", lambda self: None)
    rig.run.go()  # stage A done, the arm still at its last pose
    trail = [np.array(goal) for goal in rig.session.meta["trail"]]
    assert len(trail) >= 3 and np.array_equal(trail[0], rig.run.hub_ticks)
    assert np.array_equal(trail[-1], rig.arm.goal)

    # A planner that cannot show the straight line from the last pose up to be safe.
    last_q = rig.run.estimate.kinematics.joint_map.angles(trail[-1][:5])
    really = _planner.Planner.path_is_safe
    monkeypatch.setattr(
        _planner.Planner,
        "path_is_safe",
        lambda self, a, b, s: not np.allclose(a, last_q) and really(self, a, b, s),
    )
    before = len(rig.monitor.log.goal)
    go_home(
        rig.monitor,
        rig.run.estimate,
        rig.cal,
        rig.board,
        rig.run.hub_ticks,
        rig.rest,
        20.0,
        6.0,
        say=lambda text: None,
        trail=trail,
    )
    driven = np.array(rig.monitor.log.goal)[before:]
    assert np.abs(driven - trail[-2]).max(axis=1).min() <= 1, "it went back through the pose before"
    assert np.abs(rig.bus.present - rig.rest).max() <= 2


def test_a_view_is_only_taken_once_the_joints_have_stood_still(tmp_path, monkeypatch):
    """Frames and joint readings reach the computer late, and by varying amounts: nothing may be
    used that was taken while the arm still moved, even when the wait before it gave up early."""
    from _routine import capture

    rig = make_run(tmp_path, monkeypatch, (0.0, 3.0, -4.0, 5.0, 0.0), until="unfold")
    monkeypatch.setattr(collect.Run, "home", lambda self: None)
    rig.run.go()  # at the first look-down pose
    monkeypatch.setattr(rig.monitor, "settle", lambda *a, **k: None)  # as if it had timed out
    rig.monitor.settings.limit_scale = 100.0  # the push that fakes the motion is not the subject
    rig.bus.max_step = 1.0
    rig.bus.goal = rig.bus.goal + [0, 0, 0, 40, 0, 0]  # the wrist creeps on for 0.4 s
    moving_until = rig.bus.time + 0.4
    shot = capture(rig.monitor, rig.wrist)
    assert shot.frames == 5 and shot.rest_ms >= 150 and shot.ticks_spread <= 3
    # The last quarter degree of a movement already counts as standing still (encoders flicker).
    first_frame = rig.bus.time - 4 / rig.wrist.fps
    assert first_frame >= moving_until + 0.1, "all five frames from well after the movement"
    assert np.abs(shot.ticks - rig.bus.present).max() <= 1, (
        "and the joint reading that goes with them"
    )


def test_wrongly_trusted_calibration_is_caught_before_the_arm_gets_low(tmp_path, monkeypatch):
    """A kinematics file that claims to be right but is 9 degrees off: the camera's own height
    estimate disagrees with the model at once, and the run stops high above the table."""
    rig = make_run(tmp_path, monkeypatch, (0.0, 9.0, -9.0, 9.0, 0.0), claims_calibrated=True)
    with pytest.raises(Stop) as stop:
        rig.run.go()
    assert stop.value.reason == "vision"
    assert rig.arm.stopped and rig.bus.torque.all(), "frozen, still holding"
    assert lowest_tip_mm(rig) > 60


def test_target_out_of_view_stops_at_the_first_pose(tmp_path, monkeypatch):
    rig = make_run(tmp_path, monkeypatch, (0.0, 2.0, -2.0, 2.0, 0.0))
    rig.wrist.blind = True
    with pytest.raises(Stop, match="not in view"):
        rig.run.go()
    assert [r["name"] for r in rig.session.records()] == ["hub"]


def test_key_during_the_run_freezes_and_park_brings_the_arm_home(tmp_path, monkeypatch):
    rig = make_run(tmp_path, monkeypatch, (0.0, 3.0, -4.0, 5.0, 0.0), key=Keys({6000: " "}))
    with pytest.raises(Stop) as stop:
        rig.run.go()
    assert stop.value.reason == "key" and rig.bus.torque.all()
    frozen_at = rig.bus.present.copy()
    assert np.abs(frozen_at - rig.rest).max() > 100, "stopped somewhere away from rest"
    with pytest.raises(Stop):
        rig.monitor.move(rig.rest, 10.0)
    # The stopped run can do no more than freeze the arm again where it already is.
    assert (
        np.array_equal(rig.bus.goal, np.rint(frozen_at))
        and np.abs(rig.bus.present - frozen_at).max() <= 1
    )

    # park.py: a fresh take-over of the holding arm, with what the session had learned
    estimate = Estimate.from_json(rig.session.meta["estimate"])
    arm = Arm(rig.bus, rig.cal)
    arm.start()
    clock = FakeClock()
    monitor = Monitor(arm, estimate.kinematics.joint_map, clock=clock, sleep=clock.sleep)
    go_home(
        monitor,
        estimate,
        rig.cal,
        rig.board,
        rig.session.meta["hub_ticks"],
        np.array(rig.session.meta["rest_ticks"]),
        20.0,
        6.0,
        say=lambda text: None,
    )
    assert np.abs(rig.bus.present - rig.rest).max() <= 2


def test_until_hold_only_holds_and_releases(tmp_path, monkeypatch):
    rig = make_run(tmp_path, monkeypatch, (0.0, 3.0, -4.0, 5.0, 0.0), until="hold")
    rig.run.go()
    assert not rig.bus.torque.any() and rig.bus.writes == [], "no goal was ever sent"
    assert np.abs(rig.bus.present - REST).max() <= 1


def test_command_line_never_moves_without_a_terminal_or_a_measured_board(
    tmp_path, monkeypatch, capsys
):
    """collect.py must refuse before it connects: no stop key means no motion."""
    import sys

    from _lerobot_io import save_calibration
    from common import load_config
    from test_cli import SETUP

    toml = tmp_path / "setup.toml"
    toml.write_text(SETUP.format(root=tmp_path))
    cfg = load_config(toml)
    save_calibration(cfg.calibration_file, calibration())
    monkeypatch.setattr("_session.OUTPUTS", tmp_path / "outputs")
    state = {
        "ticks": REST.copy(),
        "torque": np.zeros(6, bool),
        "volts": np.full(6, 11.9),
        "temperature": np.full(6, 35.0),
        "p_gain": [16] * 6,
        "mode": [0] * 6,
    }
    monkeypatch.setattr(collect, "look", lambda cfg, calibration: state)
    opened = []
    monkeypatch.setattr(collect, "open_arm", lambda *a, **k: opened.append(a))

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["collect.py", "--setup", str(toml), *argv])
        return collect.main(), capsys.readouterr().out

    code, out = run("--dry-run")
    assert code == 0 and "plan:" in out and "drawn:" in out
    code, out = run()
    assert code == 1 and "--board-measured is needed" in out
    code, out = run("--board-measured", "245x150")
    assert code == 1 and "reprint" in out
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    code, out = run("--board-measured", "244.8x175.2")
    assert code == 1 and "needs a terminal" in out
    state["torque"] = np.ones(
        6, bool
    )  # holding its rest pose: accepted, so the terminal is what is missing
    code, out = run("--board-measured", "244.8x175.2")
    assert code == 1 and "taken over as it is" in out and "needs a terminal" in out
    state["torque"] = np.array([1, 1, 1, 0, 0, 0], bool)
    code, out = run("--board-measured", "244.8x175.2")
    assert code == 1 and "some motors only" in out
    with pytest.raises(SystemExit):
        run("--board-measured", "244.8x175.2", "--speed", "450")
    assert opened == [], "the arm was never connected"


# ---- the command itself, with the arm, the cameras and the keyboard replaced


class BlankStream:
    """A camera that delivers frames in which the target is not seen."""

    frozen = False  # True: the same frame for ever, as from a camera that has hung

    def __init__(self, camera, detector=None):
        from _board import Detection

        self.camera, self.error, self._number = camera, None, 0
        self._empty = Detection(
            np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, int), np.zeros((0, 4, 2))
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def latest(self):
        self._number += 0 if self.frozen and self._number else 1
        return Frame(self._number, np.zeros((480, 640, 3), np.uint8), self._empty)

    def wait_for_frame(self, timeout=5.0):
        return self.latest()


@pytest.fixture
def desk(tmp_path, monkeypatch, capsys):
    """collect.main() on a simulated arm: returns a function that runs it and the simulated bus."""
    import builtins
    import sys

    from _lerobot_io import save_calibration
    from common import load_config
    from test_cli import SETUP

    toml = tmp_path / "setup.toml"
    toml.write_text(SETUP.format(root=tmp_path))
    cal = calibration()
    save_calibration(load_config(toml).calibration_file, cal)
    bus = FakeBus(cal, REST, JointMap.from_lerobot(cal), torque=False)
    keys = Keys({})
    clock = FakeClock()

    def look(cfg, calibration):
        return {
            "ticks": np.rint(bus.present),
            "torque": bus.torque.copy(),
            "volts": np.full(6, 11.9),
            "temperature": np.full(6, 35.0),
            "p_gain": [16] * 6,
            "mode": [0] * 6,
        }

    def open_arm(cfg, calibration, state):
        bus.goal = np.rint(bus.present)
        bus.torque[:] = True
        arm = Arm(bus, calibration)
        arm.start()
        return arm

    class Key:
        def __enter__(self):
            return keys

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr("_session.OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(collect, "look", look)
    monkeypatch.setattr(collect, "open_arm", open_arm)
    monkeypatch.setattr(collect, "StopKey", Key)
    monkeypatch.setattr(
        collect, "Camera", lambda cfg, name, fourcc=None: SimpleNamespace(name=name)
    )
    monkeypatch.setattr(collect, "FrameStream", BlankStream)
    monkeypatch.setattr(
        collect,
        "Monitor",
        lambda arm, joint_map, settings, key: Monitor(
            arm, joint_map, settings, key, clock=clock, sleep=clock.sleep
        ),
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "yes")

    def run(*argv):
        keys.calls = 0
        monkeypatch.setattr(
            sys, "argv", ["collect.py", "--setup", str(toml), "--board-measured", "245x175", *argv]
        )
        return collect.main(), capsys.readouterr().out

    return SimpleNamespace(run=run, bus=bus, keys=keys)


def test_key_during_the_hold_step_leaves_a_limp_arm_and_the_next_step_starts(desk):
    """What the first hardware trial showed: stopping the hold test must not leave a dead end."""
    desk.keys.presses = {150: " "}
    code, out = desk.run("--until", "hold")
    assert code == 2 and "STOPPED (key)" in out
    assert not desk.bus.torque.any() and "limp again" in out and "park.py" not in out
    assert np.abs(desk.bus.present - REST).max() <= 1

    desk.keys.presses = {}
    code, out = desk.run("--until", "hold")
    assert code == 0 and "released" in out and not desk.bus.torque.any()


def test_an_arm_holding_its_rest_pose_is_taken_over(desk):
    desk.bus.torque[:] = True  # as a stop at rest used to leave it
    code, out = desk.run("--until", "hold")
    assert code == 0 and "taken over as it is" in out and not desk.bus.torque.any()


def test_a_stop_away_from_rest_keeps_the_arm_holding_and_says_how_to_go_on(desk):
    code, out = desk.run("--until", "unfold")  # the blank camera does not see the target at the top
    assert code == 2 and "STOPPED (vision)" in out and "not in view" in out
    assert desk.bus.torque.all() and np.abs(desk.bus.present - REST).max() > 300
    assert "park.py --setup" in out and "--release" in out and "limp again" not in out

    code, out = desk.run("--until", "hold")  # and a new run does not start on top of that
    assert code == 1 and "holding a pose that is not its rest pose" in out and "park.py" in out
    assert desk.bus.torque.all()


def test_a_limp_arm_that_is_not_folded_is_refused_with_the_reason(desk):
    desk.bus.present[1] += 400  # the upper arm lifted 35 degrees off its stop
    code, out = desk.run("--until", "hold")
    assert code == 1 and "does not lie in its rest pose" in out and not desk.bus.torque.any()


def test_a_camera_that_hangs_stops_the_run_with_the_arm_holding(desk, monkeypatch):
    monkeypatch.setattr(BlankStream, "frozen", True)
    code, out = desk.run("--until", "unfold")
    assert code == 2 and "stopped delivering frames" in out and desk.bus.torque.all()
