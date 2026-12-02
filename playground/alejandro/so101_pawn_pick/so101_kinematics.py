"""Forward and inverse kinematics of the SO-101 follower arm.

The joint geometry comes from so101_new_calib.urdf (SO-ARM100 project, also shipped with lelab).
In that model every joint is at 0 when the arm is in the middle pose used by lerobot's
calibration, which is where each servo reads 2047 after calibration. lerobot's own degree
values are centred on the middle of each joint's recorded range instead, so they differ from
the model's angles by a fixed offset per joint; this module converts between the two.

Units: metres and radians inside the model; lerobot degrees at the interface.
Robot frame (the URDF "base" link): z up, origin under the base, the arm's zero pose points
along -y.
"""

from __future__ import annotations

import math

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# Origin (xyz, rpy) of each revolute joint in its parent link; each joint turns about its own z.
_CHAIN = [
    ((0.0207909, -0.0230745, 0.0948817), (-3.14159, 6.03684e-16, 1.5708)),  # shoulder_pan
    ((-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),  # shoulder_lift
    ((-0.11257, -0.028, 2.46331e-16), (-1.22818e-15, 5.75928e-16, 1.5708)),  # elbow_flex
    ((-0.1349, 0.0052, 1.65232e-16), (3.2474e-15, 2.86219e-15, -1.5708)),  # wrist_flex
    ((0.0, -0.0611, 0.0181), (1.5708, -9.38083e-08, 3.14159)),  # wrist_roll
]
# Fingertip of the fixed jaw in the gripper frame (the URDF's gripper_frame_link).
TOOL_POINT = np.array([-0.0079, -0.000218, -0.0981, 1.0])
DOWN = np.array([0.0, 0.0, -1.0])
HALF_TURN = 2047  # raw servo position at the calibration middle pose
STEPS_PER_TURN = 4096


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


_ORIGINS = []
for _xyz, _r in _CHAIN:
    _m = np.eye(4)
    _m[:3, :3] = _rpy(*_r)
    _m[:3, 3] = _xyz
    _ORIGINS.append(_m)


def _rot_z(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def fk(q: np.ndarray) -> np.ndarray:
    """4x4 pose of the gripper frame for model joint angles q (5 values, radians)."""
    m = np.eye(4)
    for origin, qi in zip(_ORIGINS, q):
        m = m @ origin @ _rot_z(qi)
    return m


def tool_pose(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fingertip position (m) and the direction the gripper points (unit vector)."""
    m = fk(q)
    return (m @ TOOL_POINT)[:3], -m[:3, 2]


def pan_axis_xy() -> np.ndarray:
    return _ORIGINS[0][:2, 3].copy()


class SO101Kinematics:
    """Kinematics plus the conversion between lerobot degrees and model angles."""

    def __init__(self, calibration: dict, limits_deg: dict[str, tuple[float, float]] | None = None):
        """calibration: lerobot's {motor: MotorCalibration} (or dicts with range_min/range_max)."""
        self.mid = {}
        for m in ARM_JOINTS:
            cal = calibration[m]
            lo = cal["range_min"] if isinstance(cal, dict) else cal.range_min
            hi = cal["range_max"] if isinstance(cal, dict) else cal.range_max
            self.mid[m] = (lo + hi) / 2
        # model-angle limits (radians), from lerobot degree limits
        self.q_lo = np.full(5, -math.pi)
        self.q_hi = np.full(5, math.pi)
        if limits_deg:
            for i, m in enumerate(ARM_JOINTS):
                lo, hi = limits_deg[m]
                self.q_lo[i] = self.to_q({**{n: 0.0 for n in ARM_JOINTS}, m: lo})[i]
                self.q_hi[i] = self.to_q({**{n: 0.0 for n in ARM_JOINTS}, m: hi})[i]

    # ---- unit conversion

    def to_q(self, joints_deg: dict[str, float]) -> np.ndarray:
        """lerobot degrees -> model radians."""
        q = np.zeros(5)
        for i, m in enumerate(ARM_JOINTS):
            raw = joints_deg[m] * (STEPS_PER_TURN - 1) / 360 + self.mid[m]
            q[i] = (raw - HALF_TURN) * 2 * math.pi / STEPS_PER_TURN
        return q

    def to_joints(self, q: np.ndarray) -> dict[str, float]:
        """model radians -> lerobot degrees."""
        out = {}
        for i, m in enumerate(ARM_JOINTS):
            raw = float(q[i]) * STEPS_PER_TURN / (2 * math.pi) + HALF_TURN
            out[m] = (raw - self.mid[m]) * 360 / (STEPS_PER_TURN - 1)
        return out

    def tool(self, joints_deg: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        return tool_pose(self.to_q(joints_deg))

    # ---- inverse kinematics

    def ik(
        self,
        target: np.ndarray,
        seed: np.ndarray,
        roll: float | None = None,
        tilt_weight: float = 0.1,
        iterations: int = 80,
    ) -> tuple[np.ndarray, float, float]:
        """Joint angles putting the fingertip at `target` with the gripper pointing straight down.

        Solves pan, shoulder_lift, elbow_flex and wrist_flex from `seed` (model radians) by damped
        least squares, keeping wrist_roll at `roll` (or the seed's). Returns (q, position error in
        metres, tilt from vertical in degrees).
        """
        q = np.array(seed, dtype=float)
        if roll is not None:
            q[4] = roll
        q = np.clip(q, self.q_lo, self.q_hi)

        def residual(qq):
            p, a = tool_pose(qq)
            return np.concatenate([p - target, tilt_weight * (a - DOWN)])

        f = residual(q)
        damping = 1e-4
        for _ in range(iterations):
            if np.linalg.norm(f[:3]) < 1e-4 and np.linalg.norm(f[3:]) < tilt_weight * 0.005:
                break
            J = np.empty((6, 4))
            for j in range(4):
                dq = q.copy()
                dq[j] += 1e-5
                J[:, j] = (residual(dq) - f) / 1e-5
            step = np.linalg.solve(J.T @ J + damping * np.eye(4), -J.T @ f)
            step = np.clip(step, -0.3, 0.3)
            candidate = q.copy()
            candidate[:4] = np.clip(q[:4] + step, self.q_lo[:4], self.q_hi[:4])
            fc = residual(candidate)
            if np.linalg.norm(fc) < np.linalg.norm(f):
                q, f = candidate, fc
                damping = max(damping / 3, 1e-7)
            else:
                damping *= 10
                if damping > 1e3:
                    break
        p, a = tool_pose(q)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(a @ DOWN)))))
        return q, float(np.linalg.norm(p - target)), tilt

    def ik_any(self, target: np.ndarray, current: np.ndarray, roll: float | None = None) -> tuple[np.ndarray, float, float]:
        """Like ik(), but also tries a few standard arm shapes, for big moves.

        Keeps the best solution (smallest position error, then smallest tilt, then nearest to
        `current`) among those with the elbow above the line from shoulder to wrist.
        """
        roll = current[4] if roll is None else roll
        pan = self.pan_towards(target)
        seeds = [current.copy()]
        for lift, elbow, wrist in ((40, -40, 70), (20, -10, 70), (55, -60, 80), (0, 20, 60), (30, 0, 90)):
            seeds.append(np.radians([0.0, lift, elbow, wrist, 0.0]) + np.array([pan, 0, 0, 0, 0]))
        best, best_key = None, None
        for seed in seeds:
            q, err, tilt = self.ik(target, seed, roll)
            if not self.elbow_up(q):
                continue
            key = (round(err * 1000, 1), round(tilt, 0), float(np.abs(q - current).sum()))
            if best_key is None or key < best_key:
                best, best_key = (q, err, tilt), key
        if best is None:
            return self.ik(target, current, roll)
        return best

    @staticmethod
    def pan_towards(target: np.ndarray) -> float:
        """Pan angle that turns the arm's zero-pose direction towards `target`."""
        axis = pan_axis_xy()
        p0, _ = tool_pose(np.zeros(5))
        p1, _ = tool_pose(np.array([0.1, 0, 0, 0, 0]))
        a0 = math.atan2(p0[1] - axis[1], p0[0] - axis[0])
        a1 = math.atan2(p1[1] - axis[1], p1[0] - axis[0])
        sign = 1.0 if (a1 - a0) > 0 else -1.0
        at = math.atan2(target[1] - axis[1], target[0] - axis[0])
        d = (at - a0 + math.pi) % (2 * math.pi) - math.pi
        return sign * d

    @staticmethod
    def elbow_up(q: np.ndarray) -> bool:
        m = np.eye(4)
        points = []
        for origin, qi in zip(_ORIGINS, q):
            m = m @ origin @ _rot_z(qi)
            points.append(m[:3, 3].copy())
        shoulder, elbow, wrist = points[1], points[2], points[3]
        t = np.clip((elbow - shoulder) @ (wrist - shoulder) / max(1e-9, (wrist - shoulder) @ (wrist - shoulder)), 0, 1)
        on_line = shoulder + t * (wrist - shoulder)
        return elbow[2] >= on_line[2] - 0.005


def radial_frame(tool_xy: np.ndarray) -> np.ndarray:
    """2x2 matrix whose columns are the outward (radial) and sideways (tangential) directions."""
    d = np.asarray(tool_xy[:2]) - pan_axis_xy()
    r = d / max(1e-9, np.linalg.norm(d))
    return np.column_stack([r, [-r[1], r[0]]])
