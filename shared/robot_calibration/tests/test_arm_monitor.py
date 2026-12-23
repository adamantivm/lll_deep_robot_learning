import os
import pty
import time

import numpy as np
import pytest
from _arm import GUARD_TICKS, MAX_STEP_TICKS, Arm, ArmError, is_folded, rest_ticks
from _lerobot_io import DEG_PER_TICK, MOTORS
from _monitor import Monitor, MonitorSettings, Stop, StopKey
from fake_bus import FakeBus, FakeClock
from kinematics import JointMap
from lerobot.motors import MotorCalibration

RANGES = {
    "shoulder_pan": (-1397, 616, 3342),
    "shoulder_lift": (1839, 907, 3240),
    "elbow_flex": (1792, 916, 3111),
    "wrist_flex": (1789, 756, 3084),
    "wrist_roll": (-1943, 151, 3946),
    "gripper": (1372, 2038, 3511),
}
REST = np.array([1813, 912, 3109, 910, 1829, 2059.0])  # folded on the lift and elbow end stops
UP = np.array([2100, 1700, 1700, 2900, 1050, 2900.0])  # a look-down pose well inside every limit
PERIOD = 0.01


def calibration():
    return {
        m: MotorCalibration(id=i + 1, drive_mode=0, homing_offset=h, range_min=lo, range_max=hi)
        for i, (m, (h, lo, hi)) in enumerate(RANGES.items())
    }


class Keys:
    """A stop key that is 'pressed' on a chosen call."""

    def __init__(self, presses: dict[int, str]):
        self.presses, self.calls = presses, 0

    def pressed(self):
        self.calls += 1
        return self.presses.get(self.calls)


def rig(ticks=UP, settings=None, key=None, **bus_options):
    cal = calibration()
    joint_map = JointMap.from_lerobot(cal)
    bus = FakeBus(cal, ticks, joint_map, PERIOD, **bus_options)
    arm = Arm(bus, cal)
    arm.start()
    clock = FakeClock()
    return bus, arm, Monitor(arm, joint_map, settings, key, clock=clock, sleep=clock.sleep)


# ---- the command gate


def test_gate_refuses_jumps_and_goals_outside_the_limits():
    bus, arm, _ = rig()
    arm.command(UP + [MAX_STEP_TICKS, 0, 0, 0, 0, 0])
    with pytest.raises(ArmError, match="jumps"):
        arm.command(UP + [3 * MAX_STEP_TICKS, 0, 0, 0, 0, 0])
    writes = len(bus.writes)
    arm.command(arm.goal)  # nothing new: nothing sent
    assert len(bus.writes) == writes
    # walk the pan joint to the edge of what is allowed; one more step is refused
    limit = RANGES["shoulder_pan"][2] - GUARD_TICKS
    while arm.goal[0] + MAX_STEP_TICKS <= limit:
        arm.command(arm.goal + [MAX_STEP_TICKS, 0, 0, 0, 0, 0])
    with pytest.raises(ArmError, match="outside its limits"):
        arm.command(arm.goal + [MAX_STEP_TICKS, 0, 0, 0, 0, 0])


def test_gate_lets_an_arm_on_its_end_stops_come_inwards_only():
    _, arm, _ = rig(REST)  # lift 5 ticks and elbow 2 ticks from their limits: inside the guard band
    with pytest.raises(ArmError, match="outside its limits"):
        arm.command(REST + [0, -3, 0, 0, 0, 0])
    arm.command(REST + [0, 6, -6, 0, 0, 0])
    assert is_folded(calibration(), REST) and not is_folded(calibration(), UP)


def test_nothing_moves_the_arm_after_a_hold():
    bus, arm, _ = rig()
    bus.present += 7  # the arm is not exactly on its goal
    arm.hold("test")
    assert np.array_equal(bus.goal, np.rint(bus.present)) and bus.torque.all(), (
        "frozen where it is, torque on"
    )
    writes = len(bus.writes)
    with pytest.raises(ArmError, match="stopped"):
        arm.command(arm.goal)
    assert len(bus.writes) == writes
    arm.hold("again")  # harmless
    assert arm.stopped == "test"


def test_start_refuses_an_arm_that_is_limp_or_far_from_its_goal():
    cal = calibration()
    with pytest.raises(ArmError, match="torque is not on"):
        Arm(FakeBus(cal, UP, JointMap.from_lerobot(cal), torque=False), cal).start()
    bus = FakeBus(cal, UP, JointMap.from_lerobot(cal))
    bus.goal[1] += 200
    bus.max_step = 0
    with pytest.raises(ArmError, match="away from its goal"):
        Arm(bus, cal).start()


def test_rest_pose_backs_off_the_end_stops_and_opens_the_gripper():
    rest = rest_ticks(calibration(), REST)
    back_off = 3 / DEG_PER_TICK
    assert rest[1] >= 907 + back_off - 1 and rest[2] <= 3111 - back_off + 1
    assert rest[0] == REST[0] and rest[3] == REST[3], (
        "joints that are clear of their stops stay put"
    )
    assert np.isclose(rest[5], 2038 + 0.9 * (3511 - 2038), atol=1)


# ---- moving under watch


def test_move_arrives_smoothly_and_never_faster_than_asked():
    bus, arm, monitor = rig()
    target = UP + np.array([0, 400, -300, 0, 150, 0.0])  # largest change 400 ticks = 35 degrees
    speed = 10.0
    monitor.move(target, speed)
    goals = np.array(monitor.log.goal)
    per_tick = np.abs(np.diff(goals, axis=0)).max() * DEG_PER_TICK
    assert per_tick <= speed * PERIOD + 1.01 * DEG_PER_TICK, "goal rate above the speed limit"
    assert np.array_equal(arm.goal, target)
    expected = 1.5 * 400 * DEG_PER_TICK / speed
    assert abs(len(goals) * PERIOD - expected) < 0.05
    monitor.wait(1.0)
    assert np.abs(bus.present - target).max() <= 1


def test_blocked_joint_trips_the_current_ceiling():
    bus, arm, monitor = rig()
    wall = UP[0] + 60
    bus.blocks.append(lambda present, wanted: np.r_[min(wanted[0], wall), wanted[1:]])
    with pytest.raises(Stop) as stop:
        monitor.move(UP + [400, 0, 0, 0, 0, 0], 10.0)
    assert stop.value.reason == "ceiling" and "shoulder_pan" in stop.value.detail
    assert arm.stopped and np.array_equal(bus.goal, np.rint(bus.present)), (
        "frozen: no longer pushing"
    )
    pushed_for = (np.array(monitor.log.goal)[:, 0] > wall).sum() * PERIOD
    assert pushed_for < 0.6
    with pytest.raises(Stop):
        monitor.tick(arm.goal + 1)  # the gate is shut


def learn_gravity(monitor):
    """Swing lift and elbow through free air until the gravity model has seen enough."""
    for lift, elbow in ((1500, 1700), (2300, 2300), (1700, 2000), (2500, 1500), (1700, 1700)):
        monitor.move(UP + np.array([0, lift - UP[1], elbow - UP[2], 0, 0, 0.0]), 25.0)
    monitor.wait(1.0)
    assert monitor.gravity.ready[:2].all(), "lift and elbow should be learned by now"


def test_pressing_on_a_table_trips_the_gravity_check_before_the_ceiling():
    bus, arm, monitor = rig()
    learn_gravity(monitor)
    before = len(monitor.log.goal)
    # A table: the lift joint cannot come down past where it is now + a little. The spring that
    # pushes it on works against the current that carries the arm, so the total first falls.
    floor = bus.present[1] + 40
    bus.blocks.append(lambda present, wanted: np.r_[wanted[0], min(wanted[1], floor), wanted[2:]])
    with pytest.raises(Stop) as stop:
        monitor.move(arm.goal + [0, 500, 0, 0, 0, 0], 10.0)
    assert stop.value.reason == "gravity" and "shoulder_lift" in stop.value.detail
    pushed = np.array(monitor.log.goal)[before:, 1] - floor
    assert pushed.max() < 35, "should stop within about 3 degrees of commanded push"
    assert np.array(monitor.log.filtered_ma)[before:, 1].max() < 1000, "long before the ceiling"


def test_gravity_check_stays_quiet_in_free_air():
    _, _, monitor = rig()
    learn_gravity(monitor)
    for lift, elbow in ((2400, 1600), (1500, 2400), (2000, 2000)):
        monitor.move(UP + np.array([0, lift - UP[1], elbow - UP[2], 0, 0, 0.0]), 25.0)
        monitor.wait(0.5)


def test_joint_that_does_not_follow_trips_the_lag_check():
    bus, _arm, monitor = rig(settings=MonitorSettings(limit_scale=100.0))  # currents cannot trip
    bus.max_step = 0.2  # about 1.8 deg/s: far slower than the goal moves
    with pytest.raises(Stop) as stop:
        monitor.move(UP + [0, 0, 0, -600, 0, 0], 20.0)
    assert stop.value.reason == "lag" and "wrist_flex" in stop.value.detail


def test_a_soft_servo_at_full_speed_is_not_taken_for_a_blocked_one():
    # jon_desk, 2026-12-23: at LeRobot's follower gain a joint trails a moving goal by 0.1 s, and
    # elbow_flex stands 3 degrees short of its goal under the arm's weight. At 30 deg/s that made
    # 4.4 degrees of lag in free air, and a run was stopped for it.
    bus, arm, monitor = rig(settings=MonitorSettings(limit_scale=100.0))
    bus.follow_tau = 0.11
    bus.sag[1:3] = 3.0 / DEG_PER_TICK
    monitor.wait(1.0)
    for target in (UP + [300, 250, -350, 0, 0, 0], UP):
        monitor.move(target, 30.0)
    assert arm.stopped is None

    bus.blocks.append(lambda present, wanted: np.r_[wanted[:2], present[2], wanted[3:]])
    with pytest.raises(Stop, match="elbow_flex") as stop:  # the elbow held fast is still noticed
        monitor.move(UP + [0, 0, -350, 0, 0, 0], 30.0)
    assert stop.value.reason == "lag"


def test_limit_scale_loosens_the_ceiling():
    bus, _, monitor = rig(settings=MonitorSettings(limit_scale=3.0))
    bus.extra_ma[4] = 600  # a wrist_roll fault that would trip the default 300 mA ceiling
    monitor.wait(1.0)
    bus2, _, strict = rig()
    bus2.extra_ma[4] = 600
    with pytest.raises(Stop, match="wrist_roll"):
        strict.wait(1.0)


def test_a_spike_shorter_than_the_filter_does_not_trip():
    bus, _, monitor = rig()
    monitor.wait(0.3)
    bus.extra_ma[0] = 2000
    monitor.tick()
    bus.extra_ma[0] = 0
    monitor.wait(0.5)


def test_servo_trouble_and_a_silent_bus_freeze_the_arm():
    bus, arm, monitor = rig()
    bus.temperature = 70
    with pytest.raises(Stop) as stop:
        monitor.wait(1.0)
    assert stop.value.reason == "servo" and "°C" in stop.value.detail and arm.stopped

    bus, arm, monitor = rig()
    bus.fail_reads = 5
    with pytest.raises(Stop) as stop:
        monitor.tick()
    assert stop.value.reason == "bus" and arm.stopped


def test_one_wrong_health_reading_does_not_freeze_the_arm():
    # jon_desk, 2026-12-23: wrist_roll answered 73 °C once in a run, and 36 °C before and after.
    bus, arm, monitor = rig()
    bus.misread = {"Present_Temperature": 73}
    monitor.wait(1.0)
    bus.misread = {"Present_Voltage": 60}
    monitor.wait(1.0)
    assert arm.stopped is None and not bus.misread
    assert len(monitor.messages) == 2 and "73 °C" in monitor.messages[0]

    bus.volts = 90  # a supply that stays low is still a reason to stop
    with pytest.raises(Stop, match="9.0 V"):
        monitor.wait(1.0)


# ---- the stop key


def test_key_freezes_the_arm_mid_move():
    bus, _arm, monitor = rig(key=Keys({120: " "}))
    with pytest.raises(Stop) as stop:
        monitor.move(UP + [400, 0, 0, 0, 0, 0], 10.0)
    assert stop.value.reason == "key"
    assert len(monitor.log.goal) == 119, "nothing commanded on or after the tick the key arrived"
    assert np.array_equal(bus.goal, np.rint(bus.present)) and bus.torque.all()


def test_enter_answers_a_pause_and_any_other_key_stops():
    _, arm, monitor = rig(key=Keys({30: "Enter"}))
    assert monitor.wait_for_key() == "Enter" and arm.stopped is None
    monitor.move(UP + [50, 0, 0, 0, 0, 0], 10.0)  # still allowed to move
    _, arm, monitor = rig(key=Keys({30: "x"}))
    with pytest.raises(Stop):
        monitor.wait_for_key()
    assert arm.stopped


def test_stop_key_reads_a_real_terminal_and_restores_it():
    import termios

    master, slave = pty.openpty()
    with os.fdopen(slave, "rb", buffering=0) as terminal:
        before = termios.tcgetattr(terminal.fileno())
        with StopKey(terminal) as key:
            assert key.available and key.pressed() is None
            os.write(master, b" ")
            time.sleep(0.05)
            assert key.pressed() == " "
            os.write(master, b"\n")
            time.sleep(0.05)
            assert key.pressed() == "Enter"
        assert termios.tcgetattr(terminal.fileno()) == before
    os.close(master)


def test_stop_key_without_a_terminal_says_so(tmp_path):
    with open(tmp_path / "not_a_terminal", "w+") as stream:
        key = StopKey(stream)
        assert not key.available
        with key:
            assert key.pressed() is None


def test_ctrl_c_is_a_stop_not_a_crash():
    import signal

    with StopKey(open(os.devnull)) as key:
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.01)
        assert key.pressed() == "Ctrl-C" and key.pressed() is None


# ---- helpers around the tick


def test_settle_waits_for_stillness_and_work_runs_under_watch():
    _bus, arm, monitor = rig()
    monitor.move(UP + [200, 0, 0, 0, 0, 0], 30.0)
    still = monitor.settle()
    assert np.abs(still - arm.goal).max() <= 1
    ticks_before = len(monitor.log.time)
    assert monitor.while_running(lambda: (time.sleep(0.05), 42)[1]) == 42
    assert len(monitor.log.time) > ticks_before, "the arm was watched while the work ran"
    with pytest.raises(ZeroDivisionError):
        monitor.while_running(lambda: 1 / 0)
    assert monitor.peaks().keys() == set(MOTORS)
