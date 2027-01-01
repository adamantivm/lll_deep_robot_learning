"""Move the follower through safe poses and record what the wrist camera sees of the target.

MOVES THE ARM. Run it yourself, in a terminal, with the arm in view:

    python shared/robot_calibration/collect.py --setup <your setup> --board-measured 245.0x175.0

ANY KEY (or Ctrl-C) freezes the arm at once and ends the script. So does a collision that the motor
currents give away. A frozen arm keeps its torque on and stays where it is; park.py brings it home.

    --dry-run      plan and draw the plan only: no torque, no motion (works without a terminal)
    --until hold   stop after a first step: hold, unfold, sweep, wiggle, A, B (default: everything)
    --speed 10     top speed of the fastest joint, degrees per second (2 to 200)
    --initial-speed 6   the same, for the first movement: opening the gripper and unfolding

The arm has to lie folded in its rest pose when this starts: limp, or holding there. A stop while
the arm is still in its rest pose switches the torque off again. On an arm that has no
kinematics file yet the run goes in stages: high poses that are safe even if every joint zero is
12 degrees off (A), then closer ones as the zeros become known (B, C), pausing between stages.
The result is a session folder under outputs/robot_calibration/<setup>/ for solve.py.
"""

from __future__ import annotations

import functools
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _arm import ArmError, is_folded, look, open_arm, rest_ticks
from _board import Board, Detector, load_spec
from _cameras import Camera, FrameStream
from _lerobot_io import ARM_JOINTS, DEG_PER_TICK, MOTORS, load_calibration
from _monitor import Monitor, MonitorSettings, Stop, StopKey
from _planner import Leg, Settings, describe_sheet, first_pass, render_plan, sheet_pose
from _routine import (
    Estimate,
    capture,
    go_home,
    gripper_ticks,
    heights_from_view,
    to_ticks,
)
from _session import DEFAULT_BOARD, Session, detection_to_json, relative, setup_outputs
from _solver import FitOptions, View, find_signs, solve, view_points
from kinematics import CameraIntrinsics, Kinematics

sys.path.insert(0, str(HERE.parent / "lego_box"))
from common import ConfigError, config_arg_parser, load_config

STEPS = ("hold", "unfold", "sweep", "wiggle", "A", "B", "C")
POSES = {"A": 10, "B": 12}
WIGGLE_DEG = 3.0
MAX_SPEED = 200.0  # deg/s: about what the servos reach. Asked for 300, jon_cart's top out near 200
# and the lag check stops the run
READY_DEG = 6.0  # zeros known this well (worst case) before the arm goes lower than stage A
MAX_ROUNDS = 3  # how often stage A may be run before giving up
MAX_START_TURN_DEG = 30.0  # how far the folded arm may point away from the first look-down pose
AT_REST_DEG = 6.0  # an arm stopped within this of where it started has not left its rest pose


def say(text: str) -> None:
    print(text, flush=True)


def stage_settings(name: str, error_deg: float) -> Settings:
    if name == "A":
        return first_pass(error_deg)
    if name == "B":
        return Settings(error_deg=error_deg, table_margin=0.040, camera_height=(0.14, 0.38))
    return Settings(error_deg=error_deg)


def plan_stage(
    planner, settings: Settings, count: int, start_q, hub_q, label: str, near=None, first: int = 0
) -> tuple[list[Leg], int]:
    pool = planner.sample(settings, max(4 * count, 80))
    chosen = planner.spread(pool, count, first=near)
    legs, _dropped = planner.tour(start_q, chosen, settings, hub=hub_q)
    for i, leg in enumerate(legs):
        leg.pose.name = f"{label}{first + i:02d}"
    return legs, len(pool)


def parse_size(text: str) -> tuple[float, float]:
    try:
        width, height = (float(part) for part in text.lower().replace("mm", "").split("x"))
    except ValueError:
        raise SystemExit(
            f"--board-measured wants WIDTHxHEIGHT in mm, e.g. 245.0x175.0 (got {text!r})"
        ) from None
    return width, height


class Run:
    """One collection run, once the arm is holding."""

    def __init__(
        self,
        args,
        cfg,
        session,
        board,
        calibration,
        estimate,
        monitor,
        wrist,
        top,
        hub,
        first_legs,
        rest,
        stages,
    ):
        self.args, self.cfg, self.session, self.board, self.calibration = (
            args,
            cfg,
            session,
            board,
            calibration,
        )
        self.estimate, self.monitor, self.wrist, self.top = estimate, monitor, wrist, top
        # The arm as it was assumed before this run: what every fit is compared with and leans on.
        self.reference, self.first_error = estimate.kinematics, estimate.error_deg
        self.hub, self.first_legs, self.rest, self.stages = hub, first_legs, rest, stages
        self.grip = gripper_ticks(calibration)
        self.hub_ticks = to_ticks(
            estimate, hub.q, self.grip
        )  # ticks: the same place whatever we learn
        self.views: list[View] = []
        self.trail = [self.hub_ticks]  # goals since the first look-down pose: the way back
        self.speed, self.slow = args.speed, min(args.speed, 15.0)
        self.initial_speed = args.initial_speed
        self.sheet_reference = None
        self.planner = estimate.planner(calibration, board, seed=args.seed)
        # park.py reads these after a stop: where to pass through and where home is
        session.update_meta(
            hub_ticks=self.hub_ticks.tolist(), rest_ticks=np.asarray(rest, float).tolist()
        )

    # -- pieces

    def freeze(self, reason: str, detail: str):
        self.monitor.arm.hold(f"{reason}: {detail}")
        raise Stop(reason, detail)

    def give_up(self, detail: str):
        """Nothing is wrong with where the arm is, but the run cannot go on: bring the arm home
        the way it came, with what was believed on the way here, and only then stop."""
        say(f"cannot go on: {detail}")
        self.home()
        raise Stop("fit", detail)

    def drive(self, q, speed: float | None = None) -> None:
        """Move to model angles q, keeping note of the way: going home may have to retrace it
        (park.py reads it from the session after a stop)."""
        ticks = to_ticks(self.estimate, q, self.grip)
        self.trail.append(ticks)
        self.session.update_meta(trail=[goal.tolist() for goal in self.trail])
        self.monitor.move(ticks, self.speed if speed is None else speed)
        if np.abs(ticks - self.hub_ticks).max() <= 2:
            self.trail = [self.hub_ticks]  # back at the first look-down pose: a fresh start

    def record(self, name: str, stage: str, planned=None) -> None:
        shot = capture(self.monitor, self.wrist)
        arm = self.monitor.arm
        points = len(view_points(self.board, shot.detection)[0])
        heights = (
            heights_from_view(self.board, shot.detection, self.estimate) if points >= 6 else None
        )
        entry = {
            "name": name,
            "stage": stage,
            "time": time.strftime("%H:%M:%S"),
            "ticks": dict(zip(MOTORS, shot.ticks.tolist())),
            "goal": dict(zip(MOTORS, arm.goal.tolist())),
            "current_ma": dict(zip(MOTORS, np.round(self.monitor._filtered, 1).tolist())),
            "planned_deg": None if planned is None else np.degrees(planned).round(3).tolist(),
            "wrist": {
                **detection_to_json(shot.detection),
                "frames": shot.frames,
                "spread_px": round(shot.spread_px, 3),
                "rest_ms": None if np.isnan(shot.rest_ms) else round(shot.rest_ms),
                "ticks_spread": shot.ticks_spread,
            },
            "camera_height_mm": None if heights is None else round(heights[0] * 1e3, 1),
            "tip_height_mm": None if heights is None else round(heights[1] * 1e3, 1),
        }
        top_image = None
        if self.top is not None and self.top.latest() is not None:
            frame = self.top.latest()
            top_image = frame.image
            entry["top"] = {
                # solve.py places the camera from these
                "detection": detection_to_json(frame.detection),
                "corners": len(frame.detection),
                "sheet_shift_px": self.sheet_shift(frame.detection),
            }
        self.session.add_view(entry, {"wrist": shot.image, "top": top_image})
        self.views.append(
            View(
                ticks=shot.ticks[:5].copy(),
                detection=shot.detection,
                goal=arm.goal[:5].copy(),
                name=name,
            )
        )
        seen = f"{len(shot.detection):2d} corners {len(shot.detection.marker_ids):2d} markers"
        where = (
            ""
            if heights is None
            else f"   camera {heights[0] * 100:4.1f} cm, jaw tip {heights[1] * 100:4.1f} cm above the sheet"
        )
        say(f"  {name:6} {seen}{where}")
        self.guard(stage, shot, heights)

    def guard(self, stage: str, shot, heights) -> None:
        """What the camera itself says about the room left, whatever the joint zeros are."""
        if heights is None:
            return
        camera, tip = heights
        if stage in ("hub", "wiggle", "A"):
            if tip < 0.045 or camera < 0.08:
                self.freeze(
                    "vision",
                    f"the camera sees the jaw tip {tip * 1e3:.0f} mm above the sheet, where this stage keeps 100 mm and more",
                )
            return
        expected = float(self.estimate.kinematics.tip(shot.ticks[:5])[2] - self.planner.table_z)
        allowed = 0.008 + 0.004 * self.estimate.error_deg
        if tip < 0.020:
            self.freeze(
                "vision", f"the camera sees the jaw tip only {tip * 1e3:.0f} mm above the sheet"
            )
        if abs(tip - expected) > allowed:
            self.freeze(
                "vision",
                f"jaw tip {tip * 1e3:.0f} mm above the sheet by camera, {expected * 1e3:.0f} mm by the model (allowed difference {allowed * 1e3:.0f} mm)",
            )

    def sheet_shift(self, detection) -> float | None:
        """How far the sheet's corners have moved in the overhead camera since the start (pixels)."""
        if self.sheet_reference is None or len(detection) == 0:
            return None
        _, now, then = np.intersect1d(detection.ids, self.sheet_reference.ids, return_indices=True)
        if len(now) < 6:
            return None
        return round(
            float(
                np.median(
                    np.linalg.norm(
                        detection.corners[now] - self.sheet_reference.corners[then], axis=1
                    )
                )
            ),
            2,
        )

    def learn(self, stage: str) -> None:
        """Fit what has been seen so far and tighten the uncertainty the next stage is planned with."""
        size = self.session.size
        earlier = self.estimate.kinematics
        try:
            found = self.monitor.while_running(
                lambda: solve(
                    self.board,
                    self.views,
                    size,
                    self.reference,
                    bootstrap=12,
                    folds=0,
                    seed=self.args.seed,
                    # The NEAR page is held square to the robot by the base it is pushed against:
                    # that, not the pan zero the arm came with, says which way is forward.
                    pan_from_board=True,
                    initial=None if earlier is self.reference else earlier,
                )
            )
        except ValueError as e:
            self.give_up(f"cannot fit after stage {stage}: {e}")
        # Two opinions on how well the zeros are known. Refits on resampled views are blind to a
        # direction that no view pins down; the fit's own curvature is blind to views that disagree.
        std = float(
            np.max(np.maximum(np.nan_to_num(found.zero_std_deg), found.zero_formal_std_deg)[1:4])
        )
        sheet = describe_sheet(self.board, found.T_base_board)
        offsets = ", ".join(
            f"{j} {o:+.1f}°" for j, o in zip(ARM_JOINTS[:4], found.zero_offsets_deg[:4])
        )
        say(
            f"after stage {stage}: {len(found.used)} views, {found.reprojection_rms_px:.2f} px; zero corrections {offsets} (±{std:.2f}°)"
        )
        say(
            f"  sheet: {sheet['gap_mm']:.0f} mm in front of the base's runners, {sheet['lateral_mm']:+.0f} mm to the left, tilt {sheet['tilt_deg']:.1f}° (taken to lie square to the base: the pan zero is set from it)"
        )
        problems = []
        if not found.reprojection_rms_px < 2.5:
            problems.append(f"reprojection error {found.reprojection_rms_px:.1f} px")
        if sheet["tilt_deg"] > 6 or abs(sheet["height_mm"]) > 25:
            problems.append(
                f"sheet found tilted {sheet['tilt_deg']:.1f}° at height {sheet['height_mm']:.0f} mm"
            )
        if problems:
            self.give_up(f"the fit after stage {stage} does not look right ({'; '.join(problems)})")
        error = float(np.clip(3 * std + 1.0, 2.0, self.first_error))
        self.estimate = Estimate(found.kinematics, found.T_base_board, error)
        self.board = found.board  # the two pages as the pictures show them to lie
        self.monitor.joint_map = found.kinematics.joint_map
        self.planner = self.estimate.planner(self.calibration, self.board, seed=self.args.seed)
        self.session.update_meta(
            estimate=self.estimate.to_json(),
            hub_ticks=self.hub_ticks.tolist(),
            rest_ticks=self.rest.tolist(),
        )

    def home(self) -> None:
        go_home(
            self.monitor,
            self.estimate,
            self.calibration,
            self.board,
            self.hub_ticks,
            self.rest,
            self.speed,
            self.slow,
            say,
            self.trail,
        )
        if self.args.keep_torque:
            say("at rest, torque left on (--keep-torque)")
        else:
            self.monitor.arm.release()
            say("at rest, torque off")

    # -- the run

    def go(self) -> None:
        args, monitor, arm = self.args, self.monitor, self.monitor.arm
        until = args.until
        if self.top is not None:
            self.sheet_reference = self.top.wait_for_frame().detection

        say("torque is on: the arm holds its rest pose. Any key freezes it from now on.")
        monitor.wait(2.0)
        if until == "hold":
            say("holding for 10 s: try the stop key now, or wait for the arm to be released")
            monitor.wait(10.0)
            arm.release()
            say("released")
            return

        say(
            f"opening the gripper, then unfolding to the first look-down pose at {self.initial_speed:g}°/s"
        )
        monitor.move(np.r_[arm.goal[:5], self.grip], self.initial_speed)
        monitor.move(self.hub_ticks, self.initial_speed)
        self.record("hub", "hub", self.hub.q)
        if len(self.views[-1].detection.marker_ids) < 2:
            self.freeze(
                "vision",
                "the target is not in view from the first pose: check where the sheet lies and the light",
            )
        if until == "unfold":
            return self.home()

        if until == "sweep":
            say(
                "sweeping the pan joint in free air: block the forearm lightly by hand, the arm must freeze"
            )
            roomy = first_pass(self.estimate.error_deg)
            sides = []
            for swing in np.radians([25.0, -25.0]):
                q = self.hub.q.copy()
                q[0] += swing
                if not self.planner.path_is_safe(self.hub.q, q, roomy):
                    self.freeze("error", "cannot show the sweep to be clear of the arm's own base")
                sides.append(q)
            for _ in range(3):
                for q in (sides[0], sides[1], self.hub.q):
                    self.drive(q)
            say("nothing tripped during the sweep")
            return self.home()

        first_time = not self.estimate.kinematics.calibrated
        if first_time or until == "wiggle":
            say(f"wiggling each joint by ±{WIGGLE_DEG:g}° to check which way it turns")
            start = len(self.views) - 1
            for j, joint in enumerate(ARM_JOINTS):
                for sign, mark in ((1, "+"), (-1, "-")):
                    q = self.hub.q.copy()
                    q[j] += sign * np.radians(WIGGLE_DEG)
                    self.drive(q, self.slow)
                    self.record(f"w{j}{mark}", "wiggle", q)
            self.drive(self.hub.q, self.slow)
            self.check_signs(self.views[start:])
        if until == "wiggle":
            return self.home()

        here = self.hub.q
        queue, rounds = list(self.stages), {}
        while queue:
            name = queue.pop(0)
            rounds[name] = rounds.get(name, 0) + 1
            settings = stage_settings(name, self.estimate.error_deg)
            count = POSES.get(name, args.poses)
            if self.first_legs is not None:
                legs, self.first_legs = self.first_legs, None
            else:
                hub_q = self.estimate.kinematics.joint_map.angles(self.hub_ticks[:5])
                here = self.estimate.kinematics.joint_map.angles(arm.goal[:5])
                taken = sum(view.name.startswith(name) for view in self.views)
                plan = functools.partial(
                    plan_stage, self.planner, settings, count, here, hub_q, name, first=taken
                )
                legs, _ = monitor.while_running(plan)
            if len(legs) < min(6, count):
                self.give_up(f"only {len(legs)} safe poses found for stage {name}")
            say(
                f"stage {name}: {len(legs)} poses, safe for zeros off by up to {settings.error_deg:.1f}°, at {self.speed:g}°/s"
            )
            render_plan(
                self.planner,
                self.estimate.kinematics.joint_map.angles(self.rest[:5]),
                legs,
                self.session.folder
                / "dryrun"
                / (name if rounds[name] == 1 else f"{name}{rounds[name]}"),
                f"stage {name}",
            )
            for leg in legs:
                for q in (*leg.via, leg.pose.q):
                    self.drive(q)
                self.record(leg.pose.name, name, leg.pose.q)
            if name == "C" and args.revisit:
                say(f"visiting {args.revisit} poses again, to see how repeatable the arm is")
                again = [replace(leg.pose) for leg in legs[: args.revisit]]
                hub_q = self.estimate.kinematics.joint_map.angles(self.hub_ticks[:5])
                repeat, _ = self.planner.tour(legs[-1].pose.q, again, settings, hub=hub_q)
                for i, leg in enumerate(
                    repeat
                ):  # the same goals as before: the solver pairs them up
                    leg.pose.name = f"R{i:02d}"
                    for q in (*leg.via, leg.pose.q):
                        self.drive(q)
                    self.record(leg.pose.name, "revisit", leg.pose.q)
            self.learn(name)
            if name == until:
                break
            if queue and self.estimate.error_deg > READY_DEG:
                # Going lower takes zeros that are known. The views so far do not pin them down
                # (a new arm's first poses are aimed with zeros that may be far off): look again
                # from the same safe height, aimed with what has been learnt.
                if name != "A" or rounds[name] >= MAX_ROUNDS:
                    self.give_up(
                        f"after stage {name} the zeros are still uncertain by {self.estimate.error_deg:.0f}°"
                    )
                say("  not known well enough to go lower yet: stage A again, aimed with this fit")
                queue.insert(0, "A")
            elif queue and args.pause:
                say(
                    f"paused, arm holding. ENTER goes on with stage {queue[0]}; any other key stops here."
                )
                monitor.wait_for_key()
        self.home()

    def check_signs(self, views: list[View]) -> None:
        usable = [v for v in views if len(view_points(self.board, v.detection)[0]) >= 6]
        if len(usable) < 8:
            self.freeze(
                "vision",
                f"the target was seen in only {len(usable)} of the {len(views)} wiggle views",
            )
        kin = self.estimate.kinematics
        intrinsics = kin.intrinsics or CameraIntrinsics.nominal(self.session.size)
        signs, margin = self.monitor.while_running(
            lambda: find_signs(
                self.board,
                usable,
                intrinsics,
                kin.joint_map,
                kin.T_gripper_camera,
                FitOptions(latent=False),
            )
        )
        shown = " ".join("+" if s > 0 else "-" for s in signs)
        say(f"  joint directions: {shown} (next-best combination fits {margin:.0f}x worse)")
        if not np.array_equal(signs, kin.joint_map.signs) or margin < 2.0:
            self.freeze(
                "vision",
                f"the camera says the joints turn as [{shown}], not as assumed: not going on",
            )


def main() -> int:
    parser = config_arg_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--board-measured",
        metavar="WxH",
        help="what the printed FAR pattern (page 1) measures, mm, e.g. 245.0x175.0",
    )
    parser.add_argument(
        "--board", type=Path, default=DEFAULT_BOARD, help="target description (JSON)"
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=50.0,
        help="top speed of the fastest joint, deg/s (2-200; default 50)",
    )
    parser.add_argument(
        "--initial-speed",
        type=float,
        default=6.0,
        help="the same, for the first movement: opening the gripper and unfolding to the "
        "first look-down pose, deg/s (2-200; default 6)",
    )
    parser.add_argument(
        "--poses", type=int, default=40, help="poses in the last stage (default 40)"
    )
    parser.add_argument(
        "--revisit", type=int, default=4, help="poses visited twice, for repeatability (default 4)"
    )
    parser.add_argument(
        "--until", choices=STEPS, default="C", help="stop after this step and go home"
    )
    parser.add_argument(
        "--gap-mm",
        type=float,
        help="where the target is expected: from the runners under the front of the base to "
        "the target's ROBOT SIDE edge (default: touching, as the cut-out page puts it)",
    )
    parser.add_argument(
        "--error-deg",
        type=float,
        help="how wrong the joint zeros may be (default: 12 for a new arm, 2.5 with a kinematics file)",
    )
    parser.add_argument(
        "--current-limit-scale", type=float, default=1.0, help="multiplies every current limit"
    )
    parser.add_argument(
        "--current-filter-ms", type=float, default=150.0, help="low-pass on the motor currents"
    )
    parser.add_argument(
        "--lag-deg",
        type=float,
        default=6.0,
        help="how far a joint may be from where its goal was 0.1 s ago (default 6)",
    )
    parser.add_argument(
        "--no-pause",
        dest="pause",
        action="store_false",
        help="do not wait for ENTER between stages",
    )
    parser.add_argument("--keep-torque", action="store_true", help="leave torque on at the end")
    parser.add_argument("--dry-run", action="store_true", help="plan and draw only")
    parser.add_argument("--label", default="", help="added to the session folder's name")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 2.0 <= args.speed <= MAX_SPEED:
        parser.error(f"--speed must be between 2 and {MAX_SPEED:g} deg/s")
    if not 2.0 <= args.initial_speed <= MAX_SPEED:
        parser.error(f"--initial-speed must be between 2 and {MAX_SPEED:g} deg/s")

    try:
        cfg = load_config(args.setup)
    except ConfigError as e:
        say(f"config: {e}")
        return 1
    spec = load_spec(args.board)
    if args.board_measured:
        width, height = parse_size(args.board_measured)
        if abs(width / spec.width_mm - 1) > 0.03 or abs(height / spec.height_mm - 1) > 0.03:
            say(
                f"the FAR pattern should measure about {spec.width_mm:g} x {spec.height_mm:g} mm; {width:g} x {height:g} is more than 3 % off: reprint at 100 %"
            )
            return 1
        spec = replace(spec, measured_width_mm=width, measured_height_mm=height)
    elif not args.dry_run:
        say(
            "--board-measured is needed: measure the printed FAR pattern (page 1) with a ruler (outer edges of the squares), WIDTHxHEIGHT"
        )
        return 1
    board = Board(spec)
    calibration = load_calibration(cfg.calibration_file)
    kinematics = Kinematics.for_setup(cfg)
    first_time = not kinematics.calibrated
    error = args.error_deg or (12.0 if first_time else 2.5)
    estimate = Estimate(
        kinematics,
        sheet_pose(board, gap=None if args.gap_mm is None else args.gap_mm * 1e-3),
        error,
    )
    stages = [s for s in (("A", "B", "C") if first_time else ("C",))]

    # 1. Look, without touching.
    try:
        state = look(cfg, calibration)
    except Exception as e:  # noqa: BLE001 (ArmError, or the port is simply not there)
        say(f"arm: {type(e).__name__}: {e}")
        return 1
    folded = is_folded(calibration, state["ticks"])
    limp, holding = not state["torque"].any(), bool(state["torque"].all())
    torque = "off" if limp else "ON, holding" if holding else "ON for some motors only"
    say(
        f"arm: {state['volts'].min():.1f} V, {state['temperature'].max():.0f} °C, torque {torque}, "
        f"{'folded at rest' if folded else 'NOT in its rest pose'}"
    )
    # A run starts from the folded rest pose: limp, or holding there (as a stop at rest leaves it).
    problem = None
    if not (limp or holding):
        problem = f"torque is on for some motors only. Hold the arm and run:  python shared/robot_calibration/park.py --setup {cfg.setup} --release"
    elif not folded and holding:
        problem = (
            "the arm is holding a pose that is not its rest pose. Bring it home with\n"
            f"  python shared/robot_calibration/park.py --setup {cfg.setup}\n"
            "or hold it, run the same with --release, and fold it by hand."
        )
    elif not folded:
        problem = "the arm does not lie in its rest pose. Fold it by hand: upper arm back, forearm folded onto it, facing forwards."
    rest = rest_ticks(calibration, state["ticks"])

    # 2. Plan.
    planner = estimate.planner(calibration, board, seed=args.seed)
    roomy = first_pass(error)
    pool = planner.sample(roomy, 150)
    hub = planner.first_look(roomy, pool)
    if hub is None:
        say("no safe first pose found: is the sheet where --gap-mm says?")
        return 1
    start_q = kinematics.joint_map.angles(state["ticks"][:5])
    turned = float(np.degrees(start_q[0] - hub.q[0]))
    if abs(turned) > MAX_START_TURN_DEG:
        say(
            f"the folded arm points {abs(turned):.0f}° away from the sheet. Turn it by hand (torque is off) "
            f"to face forwards, within {MAX_START_TURN_DEG:g}°: it should unfold over the sheet, not swing in from the side."
        )
        if not args.dry_run:
            return 1
    if not planner.path_is_safe(start_q, hub.q, roomy):
        say("cannot show a safe way from the present pose up to the first look-down pose")
        return 1
    first = stages[0]
    legs, pool_size = plan_stage(
        planner,
        stage_settings(first, error),
        POSES.get(first, args.poses),
        hub.q,
        hub.q,
        first,
        near=hub,
    )
    reach = np.max(
        [planner.scene.extent(leg.pose.q) for leg in legs] + [planner.scene.extent(hub.q)], axis=0
    )
    limit = np.array(roomy.reach)  # later stages are planned as the run learns: they stay in this
    say(
        f"plan: {'new arm, zeros may be off by' if first_time else 'calibrated arm, zeros within'} {error:g}°; stages {' -> '.join(stages)}"
    )
    say(
        f"  first pose: camera {hub.camera_height * 100:.0f} cm up, {hub.corners} corners expected, {hub.clearance[0] * 1e3:.0f} mm room above the table in the worst case"
    )
    say(
        f"  stage {first}: {len(legs)} poses (from {pool_size} candidates); the arm reaches {reach[0] * 100:.0f} cm forward, {reach[1] * 100:.0f} cm sideways, {reach[2] * 100:.0f} cm up"
    )
    pictures = render_plan(
        planner,
        kinematics.joint_map.angles(rest[:5]),
        [Leg(hub), *legs],
        setup_outputs(cfg) / "dryrun",
        f"stage {first}",
    )
    say("  drawn: " + ", ".join(relative(p) for p in pictures))
    if args.dry_run:
        return 0

    # 3. The operator.
    if problem:
        say(f"not started: {problem}")
        return 1
    if holding:
        say(
            "the arm is holding its rest pose (torque on, as a stop left it): it is taken over as it is"
        )
    if not sys.stdin.isatty():
        say(
            "this needs a terminal: the stop key is read from it. Run it yourself in a devcontainer terminal."
        )
        return 1
    say("")
    say(
        f"About to MOVE the follower arm '{cfg.robot_id}' at up to {max(args.speed, args.initial_speed):g}°/s."
    )
    say(
        f"  - Keep clear: {limit[0] * 100 + 5:.0f} cm in front of the base, {limit[1] * 100 + 5:.0f} cm to each side, {limit[2] * 100 + 5:.0f} cm up."
    )
    say("    No cables, cups, hands, the other arm or the camera stand in that space.")
    say(
        "  - Both pages of the target lie flat and taped in front of the base, page 2's edge against it."
    )
    say(
        "  - ANY KEY (space bar) or Ctrl-C freezes the arm. Power off is the last resort: the arm then falls."
    )
    if input("Type 'yes' and ENTER to start: ").strip().lower() != "yes":
        say("not started")
        return 1

    # 4. Go.
    detector = Detector(board)
    wrist = FrameStream(
        Camera(cfg, "wrist", fourcc="YUYV"), detector
    )  # uncompressed: cleaner corners
    top = FrameStream(Camera(cfg, "top"), detector) if "top" in cfg.cameras else None
    code = 0
    with wrist, top if top is not None else _Nothing():
        size = wrist.wait_for_frame().image.shape[1::-1]
        session = Session.create(
            cfg,
            spec,
            calibration,
            kinematics,
            size,
            args.label,
            {
                "speed_deg_s": args.speed,
                "initial_speed_deg_s": args.initial_speed,
                "stages": stages,
                "until": args.until,
                "estimate": estimate.to_json(),
                "top_image_size": None
                if top is None
                else list(top.wait_for_frame().image.shape[1::-1]),
            },
        )
        say(f"session: {relative(session.folder)}")
        with StopKey() as key:
            try:
                now = look(cfg, calibration)
                moved = np.abs(now["ticks"][:5] - state["ticks"][:5]).max() > 25
                if moved or not np.array_equal(now["torque"], state["torque"]):
                    raise ArmError("the arm was moved or switched since the plan was made")
                arm = open_arm(cfg, calibration, now)
            except Exception as e:  # noqa: BLE001 (nothing has moved yet: say why and leave)
                say(f"not started: {type(e).__name__}: {e}")
                return 1
            settings = MonitorSettings(
                limit_scale=args.current_limit_scale,
                filter_ms=args.current_filter_ms,
                lag_deg=args.lag_deg,
            )
            monitor = Monitor(arm, kinematics.joint_map, settings, key)
            run = Run(
                args,
                cfg,
                session,
                board,
                calibration,
                estimate,
                monitor,
                wrist,
                top,
                hub,
                legs,
                rest,
                stages,
            )
            try:
                run.go()
            except Stop as stop:
                code = 2
                say(f"\nSTOPPED ({stop.reason}): {stop.detail}")
            except Exception:  # noqa: BLE001 (whatever it is, the arm must not be left moving)
                arm.hold("error in the script")
                code = 3
                say("\nSTOPPED by an error in the script:")
                traceback.print_exc()
            finally:
                monitor.save(session.folder / "monitor" / "ticks.npz")
                peaks = monitor.peaks()
                torque_on = arm.stopped is None or not arm.stopped.startswith("released")
                released_at_rest = False
                if code and torque_on:
                    try:
                        away = np.abs(arm.read().ticks[:5] - now["ticks"][:5]).max() * DEG_PER_TICK
                        if away < AT_REST_DEG:
                            arm.release()
                            torque_on, released_at_rest = False, True
                    except Exception:  # noqa: BLE001, S110 (then it simply stays as it is: holding)
                        pass
                arm.close()
        shift = (
            run.sheet_shift(top.latest().detection)
            if top is not None and top.latest() is not None
            else None
        )
        session.update_meta(
            outcome=code,
            peak_current_ma=peaks,
            sheet_shift_px=shift,
            monitor_notes=monitor.messages,
        )
    say("peak filtered currents (mA): " + ", ".join(f"{m} {v:.0f}" for m, v in peaks.items()))
    for note in monitor.messages:
        say(f"note: {note}")
    if shift is not None and shift > 2.5:
        say(
            f"WARNING: the sheet appears to have moved by {shift:.1f} px in the overhead camera. If it was bumped, collect again."
        )
    if code:
        if released_at_rest:
            say(
                "The arm had not left its rest pose, so its torque was switched off: it is limp again."
            )
        if torque_on and code in (2, 3):
            say(
                "The arm is holding where it stopped, torque on. Nothing will move it until you say so:"
            )
            say(f"  to bring it home:  python shared/robot_calibration/park.py --setup {cfg.setup}")
            say(
                f"  to let it go limp: hold it, then  python shared/robot_calibration/park.py --setup {cfg.setup} --release"
            )
        say(f"What was recorded is in {relative(session.folder)}")
    else:
        say(f"done: {len(run.views)} views in {relative(session.folder)}")
        if args.until == "C":
            say(f"next:  python shared/robot_calibration/solve.py {relative(session.folder)}")
    return code


class _Nothing:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return None


if __name__ == "__main__":
    sys.exit(main())
