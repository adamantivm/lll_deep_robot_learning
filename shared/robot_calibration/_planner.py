"""Where the arm may go: the sheet on the table, what the wrist camera would see from a pose, how
much room a pose leaves, and which poses and paths stay safe while the joint zeros are uncertain.

"Safe under an error of E degrees" means: the clearances hold for the commanded angles and for every
combination of +-E on shoulder_lift, elbow_flex, wrist_flex and wrist_roll (with pan off by +-E too).
A fresh arm is planned with E = 12; once a fit exists, E shrinks to what that fit can still be wrong by.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from _board import BOARD_ORIGIN_ON_PAGE_MM, LETTER_MM, Board, Detection, predict_detection
from _lerobot_io import ARM_JOINTS
from kinematics import CameraIntrinsics, Kinematics, fk, invert, model, mujoco_model

# From the base mesh of the CAD model, in the base frame (metres).
BASE_FRONT_X = 0.0646
BASE_HALF_WIDTH = 0.0555
PAN_AXIS_X = 0.0388

FAR = 0.2  # clearances are measured up to this distance (metres)
DISTAL = ("lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw")
# Links that touch when the arm is folded at rest: these contacts ARE the end stops.
FOLD_PAIRS = (("shoulder", "lower_arm"), ("shoulder", "wrist"), ("upper_arm", "wrist"))
OTHER_PAIRS = (
    ("base", DISTAL),
    ("shoulder", ("gripper", "camera_mount", "moving_jaw")),
    ("upper_arm", ("gripper", "camera_mount", "moving_jaw")),
    ("lower_arm", ("gripper", "camera_mount", "moving_jaw")),
)
LOOK_DOWN_RANGES_DEG = np.array([[-45, 45], [-100, 60], [-95, 95], [-30, 100], [-170, 170]], float)


def sheet_pose(
    board: Board,
    gap: float = 0.05,
    lateral: float = 0.0,
    yaw_deg: float = 0.0,
    table_z: float = 0.0,
) -> np.ndarray:
    """T_base_board for a sheet lying in front of the robot the way the README asks for it.

    gap: from the front edge of the base to the sheet's ROBOT SIDE edge. lateral: sheet centre to
    the robot's left of its centre line. yaw_deg: sheet turned anticlockwise seen from above.
    The board frame has x to the robot's right, y towards the robot and z into the table.
    """
    spec = board.spec
    width, height = np.array([spec.width_mm, spec.height_mm]) * spec.scale * 1e-3
    robot_side_margin = (LETTER_MM[1] - BOARD_ORIGIN_ON_PAGE_MM[1] - spec.height_mm) * 1e-3
    centre = np.array([BASE_FRONT_X + gap + robot_side_margin + height / 2, lateral, table_z])
    yaw = np.radians(yaw_deg)
    turn = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    R = turn @ np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = centre - R @ np.array([width / 2, height / 2, 0.0])
    return T


def describe_sheet(board: Board, T_base_board: np.ndarray) -> dict:
    """Where a sheet lies, in the words of sheet_pose: gap, lateral offset, yaw, height and tilt."""
    spec = board.spec
    width, height = np.array([spec.width_mm, spec.height_mm]) * spec.scale * 1e-3
    R = T_base_board[:3, :3]
    centre = T_base_board[:3, 3] + R @ np.array([width / 2, height / 2, 0.0])
    away = -R[:, 1]  # the sheet's "away from the robot" direction
    robot_side_margin = (LETTER_MM[1] - BOARD_ORIGIN_ON_PAGE_MM[1] - spec.height_mm) * 1e-3
    return {
        "gap_mm": float((centre[0] - height / 2 - robot_side_margin - BASE_FRONT_X) * 1e3),
        "lateral_mm": float(centre[1] * 1e3),
        "yaw_deg": float(np.degrees(np.arctan2(away[1], away[0]))),
        "height_mm": float(centre[2] * 1e3),
        "tilt_deg": float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1)))),
    }


# ---- how much room a pose leaves


class Scene:
    """The collision model: distance from the arm to the table and to itself at a joint pose."""

    def __init__(self, table_z: float = 0.0, gripper: float = 1.0):
        import mujoco

        self._mujoco = mujoco
        self.m = mujoco_model()
        self.d = mujoco.MjData(self.m)
        self.gripper, self.table_z = gripper, table_z
        self._table = self.m.geom("table").id
        by_body: dict[str, list[int]] = {}
        for g in range(self.m.ngeom):
            if g != self._table:
                by_body.setdefault(self.m.body(self.m.geom_bodyid[g]).name, []).append(g)

        def solid(body: str) -> list[int]:  # the jaws' slivers only matter against the table
            return [g for g in by_body[body] if self.m.geom_rbound[g] > 0.008]

        self._table_geoms = [g for body in ("upper_arm", *DISTAL) for g in by_body[body]]
        self._fold = [(a, b) for x, y in FOLD_PAIRS for a in solid(x) for b in solid(y)]
        self._other = [
            (a, b) for x, ys in OTHER_PAIRS for y in ys for a in solid(x) for b in solid(y)
        ]
        self._moving = np.array(self._table_geoms)

    def _place(self, q) -> None:
        self.d.qpos[:5] = q
        self.d.qpos[5] = self.gripper
        self._mujoco.mj_kinematics(self.m, self.d)

    def clearance(self, q) -> np.ndarray:
        """(table, fold, other) distances in metres at joint angles q, capped at FAR.
        Negative means the shapes overlap."""
        self._place(q)
        distance = self._mujoco.mj_geomDistance
        # The model's table plane lies at z = 0 and MuJoCo does not re-place a fixed plane, so a
        # table at another height is had by measuring to z = 0 and taking the height off.
        reach = FAR + abs(self.table_z)
        return np.array(
            [
                min(
                    FAR,
                    min(
                        distance(self.m, self.d, g, self._table, reach, None)
                        for g in self._table_geoms
                    )
                    - self.table_z,
                ),
                min(distance(self.m, self.d, a, b, FAR, None) for a, b in self._fold),
                min(distance(self.m, self.d, a, b, FAR, None) for a, b in self._other),
            ]
        )

    def extent(self, q) -> np.ndarray:
        """How far the moving links reach: (max x, max |y|, max z), bounding spheres included."""
        self._place(q)
        centre, radius = self.d.geom_xpos[self._moving], self.m.geom_rbound[self._moving]
        return np.array(
            [
                (centre[:, 0] + radius).max(),
                (np.abs(centre[:, 1]) + radius).max(),
                (centre[:, 2] + radius).max(),
            ]
        )


def error_cases(error_deg: float) -> np.ndarray:
    """(k, 5) joint errors in radians that a pose has to survive: none, and every corner."""
    if error_deg <= 0:
        return np.zeros((1, 5))
    corners = [
        (1 if i % 2 else -1, *signs) for i, signs in enumerate(itertools.product([-1, 1], repeat=4))
    ]
    return np.radians(error_deg) * np.array([(0, 0, 0, 0, 0), *corners], float)


def path_ok(values: np.ndarray, margins: np.ndarray, slack: float = 0.001) -> bool:
    """Whether clearances along a path, (k, 3), are acceptable.

    Normally every value has to be above its margin. The arm may however start or end in a place
    with less room than that (folded at its own end stops, or wherever a stop left it): such a
    stretch is accepted at an end of the path only, and only while whatever is short of its margin
    keeps getting better on the way out (or worse on the way in, never back and forth).
    """
    values, margins = np.asarray(values, float), np.asarray(margins, float)
    short = np.minimum(values, margins)  # only what is below a margin has to behave

    def rising(v: np.ndarray) -> bool:
        return bool(np.all(np.diff(v, axis=0) >= -slack))

    free = np.flatnonzero((values >= margins).all(axis=1))
    if len(free) == 0:
        return rising(short) or rising(short[::-1])
    first, last = free[0], free[-1]
    if last - first + 1 != len(free):
        return False  # room was lost in the middle of the path
    return rising(short[: first + 1]) and rising(short[last:][::-1])


# ---- choosing poses


@dataclass
class Settings:
    error_deg: float = 2.0  # how wrong the joint zeros may still be
    table_margin: float = 0.035  # room above the table that must remain in every error case
    self_margin: float = 0.012  # room between links
    min_corners: int = 8  # chessboard corners the detector should report
    min_seen: float = 0.0  # share of the error cases in which the target must still be in view
    camera_height: tuple[float, float] = (0.10, 0.36)
    max_tilt_deg: float = 60.0  # camera axis from straight down
    reach: tuple[float, float, float] = (0.47, 0.33, 0.46)  # max x, |y|, z of anything that moves
    limit_guard_deg: float = 4.0  # stay this far inside the servo limits
    ranges_deg: np.ndarray = field(default_factory=lambda: LOOK_DOWN_RANGES_DEG.copy())

    @property
    def margins(self) -> np.ndarray:
        return np.array([self.table_margin, self.self_margin, self.self_margin])


def first_pass(error_deg: float = 12.0) -> Settings:
    """For an arm whose zeros are not known yet: high poses with lots of room, target surely in view."""
    return Settings(
        error_deg=error_deg,
        table_margin=0.040,
        min_corners=6,
        min_seen=0.8,
        camera_height=(0.17, 0.40),
    )


@dataclass
class Pose:
    q: np.ndarray  # (5,) model angles, radians
    clearance: np.ndarray  # (3,) worst case over the error cases: table, fold, other
    corners: int  # chessboard corners the detector should report
    camera_height: float
    name: str = ""


@dataclass
class Leg:
    pose: Pose
    via: list[np.ndarray] = field(default_factory=list)  # joint poses to pass through on the way


class Planner:
    def __init__(
        self,
        kinematics: Kinematics,
        calibration: dict,
        board: Board,
        T_base_board: np.ndarray,
        gripper: float = 1.0,
        seed: int = 0,
    ):
        self.kinematics, self.board, self.T_base_board = kinematics, board, T_base_board
        self.intrinsics = kinematics.intrinsics or CameraIntrinsics.nominal()
        # Until the camera has been calibrated its field of view is the CAD model's guess, and a
        # real lens may well show a sixth less: count only what lies well inside the picture.
        self.margin_px = 8.0 if kinematics.intrinsics is not None else 60.0
        self.table_z = float(describe_sheet(board, T_base_board)["height_mm"]) * 1e-3
        self.scene = Scene(self.table_z, gripper)
        self.rng = np.random.default_rng(seed)
        ends = kinematics.joint_map.angles(
            np.array(
                [
                    [calibration[j].range_min for j in ARM_JOINTS],
                    [calibration[j].range_max for j in ARM_JOINTS],
                ],
                float,
            )
        )
        self.q_low, self.q_high = ends.min(axis=0), ends.max(axis=0)  # what the servos allow

    # -- one pose

    def camera(self, q) -> np.ndarray:
        """T_base_camera at joint angles q."""
        return fk(q) @ self.kinematics.T_gripper_camera

    def seen(self, q) -> Detection:
        """What the detector should report from joint angles q."""
        return predict_detection(
            self.board, self.intrinsics, invert(self.camera(q)) @ self.T_base_board, self.margin_px
        )

    def robust_clearance(self, q, error_deg: float) -> np.ndarray:
        return np.min([self.scene.clearance(q + e) for e in error_cases(error_deg)], axis=0)

    def check(self, q, s: Settings) -> Pose | None:
        """The pose at q if it satisfies the settings, else None. Cheap tests first."""
        q = np.asarray(q, float)
        guard = np.radians(s.limit_guard_deg)
        if np.any(q < self.q_low + guard) or np.any(q > self.q_high - guard):
            return None
        T = self.camera(q)
        height = T[2, 3] - self.table_z
        if not s.camera_height[0] <= height <= s.camera_height[1]:
            return None
        if -T[2, 2] < np.cos(np.radians(s.max_tilt_deg)):  # optical axis against straight down
            return None
        corners = len(self.seen(q))
        if corners < s.min_corners:
            return None
        if np.any(self.scene.extent(q) > s.reach):
            return None
        clearance = self.robust_clearance(q, s.error_deg)
        if np.any(clearance < s.margins):
            return None
        if s.min_seen > 0:
            cases = error_cases(s.error_deg)
            seen = np.mean([len(self.seen(q + e).marker_ids) >= 2 for e in cases])
            if seen < s.min_seen:
                return None
        return Pose(q, clearance, corners, float(height))

    # -- many poses

    def sample(self, s: Settings, count: int, draws: int = 200000) -> list[Pose]:
        """Up to `count` random poses that satisfy the settings."""
        ranges = np.radians(s.ranges_deg)
        guard = np.radians(s.limit_guard_deg)
        low = np.maximum(ranges[:, 0], self.q_low + guard)
        high = np.minimum(ranges[:, 1], self.q_high - guard)
        if np.any(low >= high):
            return []
        found: list[Pose] = []
        for q in self.rng.uniform(low, high, size=(draws, 5)):
            pose = self.check(q, s)
            if pose is not None:
                found.append(pose)
                if len(found) >= count:
                    break
        return found

    @staticmethod
    def spread(pool: list[Pose], count: int, first: Pose | None = None) -> list[Pose]:
        """`count` poses from the pool, as different from each other as possible (in joint space)."""
        if len(pool) <= count:
            return list(pool)
        q = np.array([p.q for p in pool])
        span = np.maximum(q.max(axis=0) - q.min(axis=0), 1e-6)
        unit = (q - q.min(axis=0)) / span
        start = (unit - (first.q - q.min(axis=0)) / span) if first is not None else unit - 0.5
        chosen = [int(np.argmin(np.linalg.norm(start, axis=1)))]
        nearest = np.linalg.norm(unit - unit[chosen[0]], axis=1)
        while len(chosen) < count:
            pick = int(np.argmax(nearest))
            chosen.append(pick)
            nearest = np.minimum(nearest, np.linalg.norm(unit - unit[pick], axis=1))
        return [pool[i] for i in chosen]

    # -- paths

    def path_clearance(self, a, b, error_deg: float, step_deg: float = 2.0) -> np.ndarray:
        """Worst-case clearances, (k, 3), along the straight joint-space line from a to b."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        steps = max(2, int(np.ceil(np.degrees(np.abs(b - a).max()) / step_deg)) + 1)
        return np.array(
            [self.robust_clearance(a + t * (b - a), error_deg) for t in np.linspace(0, 1, steps)]
        )

    def path_is_safe(self, a, b, s: Settings) -> bool:
        return path_ok(self.path_clearance(a, b, s.error_deg), s.margins)

    def tour(self, start, poses: list[Pose], s: Settings, hub=None) -> tuple[list[Leg], list[Pose]]:
        """Visit the poses nearest-first from `start`. A pose that cannot be reached in a straight
        joint-space line is approached through `hub`; one that cannot be reached at all is dropped.
        Returns the legs in order and the poses left out."""
        remaining, legs, dropped = list(poses), [], []
        here = np.asarray(start, float)
        while remaining:
            order = np.argsort([np.abs(p.q - here).max() for p in remaining])
            for index in order:
                pose = remaining[index]
                if self.path_is_safe(here, pose.q, s):
                    legs.append(Leg(pose))
                    break
                if (
                    hub is not None
                    and self.path_is_safe(here, hub, s)
                    and self.path_is_safe(hub, pose.q, s)
                ):
                    legs.append(Leg(pose, via=[np.asarray(hub, float)]))
                    break
            else:  # nothing left is reachable from here
                dropped += remaining
                break
            remaining.pop(index)
            here = pose.q
        for i, leg in enumerate(legs):
            leg.pose.name = leg.pose.name or f"{i:03d}"
        return legs, dropped

    def first_look(self, s: Settings, pool: list[Pose] | None = None) -> Pose | None:
        """The pose to unfold to: facing forward, target well in view, as much room as there is."""
        pool = pool if pool is not None else self.sample(s, 150)
        forward = [
            p for p in pool if abs(np.degrees(p.q[0])) < 12 and p.corners >= s.min_corners + 2
        ] or pool
        return max(forward, key=lambda p: p.clearance[0], default=None)


# ---- pictures of a plan, to look at before anything moves


def skeleton(q, T_gripper_camera) -> tuple[np.ndarray, np.ndarray]:
    """Joint positions from the base to the fingertip, (7, 3), and the camera position."""
    q = np.asarray(q, float)
    points, T = [np.zeros(3)], np.eye(4)
    for i, fixed in enumerate(model().fixed):
        c, s = np.cos(q[i]), np.sin(q[i])
        T = T @ fixed @ np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        points.append(T[:3, 3].copy())
    points.append(T[:3, :3] @ model().tip_in_gripper + T[:3, 3])
    return np.array(points), (T @ T_gripper_camera)[:3, 3]


def predicted_view(
    planner: Planner, q, board_image: np.ndarray, px_per_mm: float, margin_mm: float
) -> np.ndarray:
    """Roughly what the wrist camera should show at q (lens distortion left out)."""
    import cv2

    T = invert(planner.camera(q)) @ planner.T_base_board
    K = planner.intrinsics.K
    scale = (
        px_per_mm * 1e3 * np.diag([*planner.board.spec.scale, 1.0])
    )  # board metres -> image pixels
    offset = np.array([[1, 0, margin_mm * px_per_mm], [0, 1, margin_mm * px_per_mm], [0, 0, 1.0]])
    to_board = np.linalg.inv(offset @ np.diag([scale[0, 0], scale[1, 1], 1.0]))
    H = K @ np.column_stack([T[:3, 0], T[:3, 1], T[:3, 3]]) @ to_board
    width, height = planner.intrinsics.size
    view = cv2.warpPerspective(
        board_image, H, (width, height), flags=cv2.INTER_AREA, borderValue=90
    )
    view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    for x, y in planner.seen(q).corners:
        cv2.circle(view, (round(x), round(y)), 4, (0, 0, 255), 1, cv2.LINE_AA)
    return view


def render_plan(planner: Planner, rest_q, legs: list[Leg], folder, title: str) -> list:
    """Save an overview (side and top view of every pose) and a sheet of predicted camera views."""
    import cv2
    from _board import render
    from matplotlib.figure import Figure

    folder.mkdir(parents=True, exist_ok=True)
    spec = planner.board.spec
    size = np.array([spec.width_mm, spec.height_mm, 0.0]) * 1e-3 * np.array([*spec.scale, 1.0])
    corners = np.array(
        [[0, 0, 0], [size[0], 0, 0], [size[0], size[1], 0], [0, size[1], 0], [0, 0, 0]]
    )
    sheet = corners @ planner.T_base_board[:3, :3].T + planner.T_base_board[:3, 3]

    fig = Figure(figsize=(13, 6))
    side, top = fig.subplots(1, 2)
    for ax, (i, j), labels in (
        (side, (0, 2), ("x forward (m)", "z up (m)")),
        (top, (0, 1), ("x forward (m)", "y left (m)")),
    ):
        ax.plot(sheet[:, i], sheet[:, j], color="tab:green", lw=3, label="sheet")
        for leg in legs:
            points, camera = skeleton(leg.pose.q, planner.kinematics.T_gripper_camera)
            ax.plot(points[:, i], points[:, j], color="tab:blue", lw=0.8, alpha=0.5)
            ax.plot(camera[i], camera[j], ".", color="tab:red", ms=4)
        points, _ = skeleton(rest_q, planner.kinematics.T_gripper_camera)
        ax.plot(points[:, i], points[:, j], color="black", lw=2, label="rest")
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    side.axhline(planner.table_z, color="gray", lw=1)
    side.plot(
        [-0.031, BASE_FRONT_X, BASE_FRONT_X, -0.031, -0.031],
        [0, 0, 0.07, 0.07, 0],
        color="gray",
        lw=1,
    )
    top.plot(
        [-0.031, BASE_FRONT_X, BASE_FRONT_X, -0.031, -0.031],
        [-BASE_HALF_WIDTH, -BASE_HALF_WIDTH, BASE_HALF_WIDTH, BASE_HALF_WIDTH, -BASE_HALF_WIDTH],
        color="gray",
        lw=1,
    )
    side.legend(loc="upper right", fontsize=8)
    fig.suptitle(f"{title}: {len(legs)} poses (blue: arm, red: camera)")
    overview = folder / "plan_overview.png"
    fig.savefig(overview, dpi=110)

    px_per_mm, margin = 4.0, 12.0
    board_image = render(planner.board, px_per_mm, margin)
    tiles = []
    for leg in legs[:24]:
        view = cv2.resize(
            predicted_view(planner, leg.pose.q, board_image, px_per_mm, margin), (320, 240)
        )
        label = f"{leg.pose.name}  {leg.pose.corners} corners  cam {leg.pose.camera_height * 100:.0f} cm  room {leg.pose.clearance[0] * 1e3:.0f} mm"
        cv2.putText(
            view, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA
        )
        tiles.append(view)
    written = [overview]
    if tiles:
        columns = 4
        while len(tiles) % columns:
            tiles.append(np.zeros_like(tiles[0]))
        views = folder / "plan_views.png"
        cv2.imwrite(
            str(views),
            np.vstack([np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]),
        )
        written.append(views)
    return written
