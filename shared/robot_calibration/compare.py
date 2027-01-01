"""How alike are our arms? Compares calibrated followers with the simple model and with each other.
Does not touch any robot: it only reads the files in setups/.

    python shared/robot_calibration/compare.py                      # every setup with a kinematics file
    python shared/robot_calibration/compare.py jon_cart julian_desk

Recorded data and policies speak LeRobot joint values in degrees. The "simple model" takes those
as the model's joint angles: zero in the middle of each joint's range. Each arm's kinematics file
(collect.py, solve.py, apply.py) says where that arm really is for the same joint values. From
the two, over a few hundred working poses, this prints and draws:

  1. per arm: how far the gripper really is from where the simple model puts it;
  2. between arms: how far apart two arms' grippers are when both are sent the same joint values,
     which is what data recorded on one arm means when it is replayed or learnt on another;
  3. wrist cameras: how differently they sit on the gripper and how differently they see the same
     thing, and what that does to where a detected object is believed to be;
  4. overhead cameras (where a setup has one calibrated): where each sits and looks relative to
     its robot's base, and how far apart the same spot on the table lands in two setups' pictures.

The picture opens in a window (--no-show: not), where pointing at a mark shows its numbers, and goes to
outputs/robot_calibration/compare/comparison.png.

Not seen by any of this: the pan and wrist-roll zeros (the calibration cannot measure them, so
every arm counts as exact there) and differences in the arms' own geometry (all are fitted to the
same CAD model; an arm that does not fit shows in its own solve.py report instead).
"""

from __future__ import annotations

import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _lerobot_io import ARM_JOINTS, LEROBOT_DEG_PER_TICK, load_calibration, middle_ticks
from _planner import LOOK_DOWN_RANGES_DEG, skeleton
from _session import OUTPUTS, kinematics_file, relative
from kinematics import CameraIntrinsics, Kinematics, fk, invert, model, rotation_angle_deg

sys.path.insert(0, str(HERE.parent / "lego_box"))
from common import SETUPS, ConfigError, load_config

OBJECT_DEPTH = 0.20  # metres in front of the camera: where "an object" is taken to be
# Categorical colours in a fixed order (validated together; a fifth arm needs a second figure).
COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
SEQUENTIAL = ("#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e")


@dataclass
class Robot:
    name: str
    kinematics: Kinematics
    calibration: dict  # LeRobot's: this is what turns ticks into the degrees that get recorded

    @property
    def middle(self) -> np.ndarray:
        middle = middle_ticks(self.calibration)
        return np.array([middle[j] for j in ARM_JOINTS], float)

    def angles(self, degrees) -> np.ndarray:
        """Where this arm's joints really are (model angles, radians) at LeRobot joint values."""
        ticks = np.asarray(degrees, float) / LEROBOT_DEG_PER_TICK + self.middle
        return self.kinematics.joint_map.angles(ticks)

    def limits_deg(self) -> np.ndarray:
        """(5, 2) the LeRobot degrees this arm can reach."""
        half = np.array(
            [
                (self.calibration[j].range_max - self.calibration[j].range_min) / 2
                for j in ARM_JOINTS
            ]
        )
        return np.column_stack([-half, half]) * LEROBOT_DEG_PER_TICK

    @property
    def zero_offsets_deg(self) -> np.ndarray:
        """Real angle minus LeRobot value, per joint: the same at every pose."""
        return np.degrees(self.angles(np.zeros(5)))


def load_robot(setup) -> Robot:
    cfg = load_config(setup)
    path = kinematics_file(cfg)
    if not path.is_file():
        raise ConfigError(
            f"{cfg.setup} has no kinematics file yet ({relative(path)}): calibrate it"
        )
    return Robot(cfg.setup, Kinematics.load(path), load_calibration(cfg.calibration_file))


def calibrated_setups() -> list[str]:
    names = []
    for toml in sorted(SETUPS.glob("*/setup.toml")):
        try:
            if kinematics_file(load_config(toml)).is_file():
                names.append(toml.parent.name)
        except ConfigError:
            continue
    return names


# ---- the numbers


def working_poses(robots: list[Robot], count: int = 400, seed: int = 0) -> np.ndarray:
    """(count, 5) LeRobot joint values that every arm can reach, spread over the poses in which
    an arm works above a table: gripper low, in front of the base."""
    low, high = LOOK_DOWN_RANGES_DEG[:, 0].copy(), LOOK_DOWN_RANGES_DEG[:, 1].copy()
    for robot in robots:
        limits = robot.limits_deg()
        low, high = np.maximum(low, limits[:, 0] + 4), np.minimum(high, limits[:, 1] - 4)
    rng = np.random.default_rng(seed)
    tcp = model().T_gripper_tcp
    found = []
    while len(found) < count:
        degrees = rng.uniform(low, high, size=(4 * count, 5))
        position = (fk(np.radians(degrees)) @ tcp)[:, :3, 3]
        ok = (position[:, 2] > 0.02) & (position[:, 2] < 0.30) & (position[:, 0] > 0.10)
        found += list(degrees[ok])
    return np.array(found[:count])


def gripper(angles) -> np.ndarray:
    """T_base_tcp for model angles (..., 5)."""
    return fk(angles) @ model().T_gripper_tcp


def apart(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (mm) and rotation (deg) between poses (n, 4, 4)."""
    distance = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1) * 1e3
    return distance, rotation_angle_deg(np.swapaxes(a[:, :3, :3], 1, 2) @ b[:, :3, :3])


def spread(values) -> dict:
    values = np.asarray(values, float)
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def camera_grid(depth: float = OBJECT_DEPTH, columns: int = 5, rows: int = 4) -> np.ndarray:
    """Points a camera looks at, (n, 3) in its own frame: a grid across the CAD camera's view."""
    nominal = CameraIntrinsics.nominal()
    width, height = nominal.size
    u, v = np.meshgrid(
        np.linspace(0.15 * width, 0.85 * width, columns),
        np.linspace(0.15 * height, 0.85 * height, rows),
    )
    K = nominal.K
    return np.column_stack(
        [
            (u.ravel() - K[0, 2]) / K[0, 0] * depth,
            (v.ravel() - K[1, 2]) / K[1, 1] * depth,
            np.full(u.size, depth),
        ]
    )


def table_grid(columns: int = 5, rows: int = 4) -> np.ndarray:
    """Spots on the table in front of a robot, (n, 3) in its base frame: where the work is."""
    x, y = np.meshgrid(np.linspace(0.10, 0.40, columns), np.linspace(-0.15, 0.15, rows))
    return np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])


def overhead(camera) -> dict:
    """Where a setup's overhead camera sits and looks, in its robot's base frame."""
    T, K = camera.T_base_camera, camera.intrinsics.K
    position, sight = T[:3, 3], T[:3, 2]
    entry = {
        "position_mm": position * 1e3,
        "down_deg": float(np.degrees(np.arccos(np.clip(-sight[2], -1.0, 1.0)))),
        "focal_px": float(K[0, 0]),
        "fov_deg": float(np.degrees(2 * np.arctan(camera.intrinsics.size[0] / 2 / K[0, 0]))),
        "size": camera.intrinsics.size,
        "pixels": camera.pixels(table_grid()),
    }
    if sight[2] < -1e-6:  # where its line of sight meets the table
        entry["looks_at_mm"] = (position - sight * position[2] / sight[2]) * 1e3
    return entry


def to_frame(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[..., :3, :3].swapaxes(-1, -2) + T[..., None, :3, 3]


def compare(robots: list[Robot], count: int = 400, seed: int = 0) -> dict:
    """Everything the report and the picture show."""
    degrees = working_poses(robots, count, seed)
    simple = gripper(np.radians(degrees))
    real = {r.name: gripper(r.angles(degrees)) for r in robots}
    cad = model().T_gripper_camera
    grid = camera_grid()
    scene = to_frame(cad, grid)  # the same things in front of every gripper, gripper frame

    out: dict = {"degrees": degrees, "robots": {}, "pairs": {}}
    for robot in robots:
        kin = robot.kinematics
        distance, rotation = apart(simple, real[robot.name])
        mount = invert(cad) @ kin.T_gripper_camera
        # An object the camera sees: where it is if everybody assumes the CAD mount and the
        # simple model, against where it is.
        in_gripper = np.linalg.norm(to_frame(kin.T_gripper_camera, grid) - scene, axis=1) * 1e3
        believed = to_frame(fk(np.radians(degrees)) @ cad, grid)
        really = to_frame(fk(robot.angles(degrees)) @ kin.T_gripper_camera, grid)
        entry = {
            "zero_offsets_deg": robot.zero_offsets_deg,
            "gripper_mm": spread(distance),
            "gripper_deg": spread(rotation),
            "gripper_mm_all": distance,
            "mount_deg": float(rotation_angle_deg(mount[:3, :3])),
            "mount_mm": float(np.linalg.norm(mount[:3, 3]) * 1e3),
            "object_in_gripper_mm": spread(in_gripper),
            "object_in_base_mm": spread(np.linalg.norm(believed - really, axis=2) * 1e3),
        }
        if kin.intrinsics is not None:
            K = kin.intrinsics.K
            entry["focal_px"] = float((K[0, 0] + K[1, 1]) / 2)
            entry["fov_deg"] = float(
                np.degrees(2 * np.arctan(kin.intrinsics.size[0] / 2 / K[0, 0]))
            )
            entry["centre_px"] = (float(K[0, 2]), float(K[1, 2]))
            entry["pixels"] = kin.intrinsics.project(to_frame(invert(kin.T_gripper_camera), scene))
            tip = invert(kin.T_gripper_camera) @ np.r_[model().tip_in_gripper, 1.0]
            entry["jaw_tip_px"] = kin.intrinsics.project(tip[:3])
        if kin.top_camera is not None:
            entry["top_camera"] = overhead(kin.top_camera)
        out["robots"][robot.name] = entry

    for a, b in itertools.combinations(robots, 2):
        distance, rotation = apart(real[a.name], real[b.name])
        between = invert(a.kinematics.T_gripper_camera) @ b.kinematics.T_gripper_camera
        seen_a = to_frame(fk(a.angles(degrees)) @ a.kinematics.T_gripper_camera, grid)
        seen_b = to_frame(fk(b.angles(degrees)) @ b.kinematics.T_gripper_camera, grid)
        pair = {
            "gripper_mm": spread(distance),
            "gripper_deg": spread(rotation),
            "camera_deg": float(rotation_angle_deg(between[:3, :3])),
            "camera_mm": float(np.linalg.norm(between[:3, 3]) * 1e3),
            "object_in_gripper_mm": spread(
                np.linalg.norm(
                    to_frame(a.kinematics.T_gripper_camera, grid)
                    - to_frame(b.kinematics.T_gripper_camera, grid),
                    axis=1,
                )
                * 1e3
            ),
            "object_in_base_mm": spread(np.linalg.norm(seen_a - seen_b, axis=2) * 1e3),
        }
        ra, rb = out["robots"][a.name], out["robots"][b.name]
        if "pixels" in ra and "pixels" in rb:
            pair["pixels"] = spread(np.linalg.norm(ra["pixels"] - rb["pixels"], axis=1))
        if "top_camera" in ra and "top_camera" in rb:
            between = invert(a.kinematics.top_camera.T_base_camera) @ (
                b.kinematics.top_camera.T_base_camera
            )
            pair["top_camera_deg"] = float(rotation_angle_deg(between[:3, :3]))
            pair["top_camera_mm"] = float(np.linalg.norm(between[:3, 3]) * 1e3)
            pair["top_pixels"] = spread(
                np.linalg.norm(ra["top_camera"]["pixels"] - rb["top_camera"]["pixels"], axis=1)
            )
        out["pairs"][(a.name, b.name)] = pair
    return out


# ---- the words


def three(entry: dict, unit: str, digits: int = 0) -> str:
    return f"{entry['median']:.{digits}f} / {entry['p95']:.{digits}f} / {entry['max']:.{digits}f} {unit}"


def report(result: dict) -> str:
    robots, pairs = result["robots"], result["pairs"]
    width = max(len(name) for name in robots) + 2
    lines = [
        f"{len(robots)} arm(s), {len(result['degrees'])} working poses. Triples are median / 95 % / worst.",
        "",
        "1. One arm against the simple model (LeRobot degrees taken as the model's angles)",
        f"   {'arm':{width}}{'zeros off: lift, elbow, wrist':>32}   {'gripper position':>22}   {'gripper direction':>22}",
    ]
    for name, r in robots.items():
        zeros = ", ".join(f"{z:+.1f}°" for z in r["zero_offsets_deg"][1:4])
        lines.append(
            f"   {name:{width}}{zeros:>32}   {three(r['gripper_mm'], 'mm'):>22}   {three(r['gripper_deg'], '°', 1):>22}"
        )
    lines += ["", "2. Two arms sent the same joint values: how far apart their grippers really are"]
    if not pairs:
        lines.append("   (needs two calibrated arms)")
    for (a, b), p in pairs.items():
        lines.append(
            f"   {a + ' / ' + b:{2 * width + 1}}   {three(p['gripper_mm'], 'mm'):>22}   {three(p['gripper_deg'], '°', 1):>22}"
        )
    lines += [
        "",
        "3. Wrist cameras",
        f"   {'arm':{width}}{'against the CAD mount':>24}   {'field of view':>14}   {'focal length':>13}   {'image centre':>14}",
    ]
    for name, r in robots.items():
        lens = (
            f"{r['fov_deg']:>12.1f}°   {r['focal_px']:>10.0f} px   {r['centre_px'][0]:>6.0f}, {r['centre_px'][1]:.0f} px"
            if "focal_px" in r
            else "(lens not calibrated)"
        )
        lines.append(
            f"   {name:{width}}{r['mount_deg']:>12.1f}°, {r['mount_mm']:>5.1f} mm   {lens}"
        )
    for (a, b), p in pairs.items():
        pixels = (
            f"; the same thing {OBJECT_DEPTH * 100:.0f} cm away lands {three(p['pixels'], 'px')} apart in their pictures"
            if "pixels" in p
            else ""
        )
        lines.append(
            f"   {a} / {b}: cameras sit {p['camera_mm']:.1f} mm and {p['camera_deg']:.1f}° apart on the gripper{pixels}"
        )
    label = 2 * width + 31
    lines += [
        "",
        f"4. An object seen {OBJECT_DEPTH * 100:.0f} cm in front of the camera: error in where it is believed to be",
        f"   {'':{label}}   {'relative to the gripper':>24}   {'relative to the base':>24}",
    ]
    for name, r in robots.items():
        lines.append(
            f"   {name + ' (simple model, CAD mount)':{label}}   {three(r['object_in_gripper_mm'], 'mm'):>24}   {three(r['object_in_base_mm'], 'mm'):>24}"
        )
    for (a, b), p in pairs.items():
        lines.append(
            f"   {a + ' / ' + b + ' (same picture, same joints)':{label}}   {three(p['object_in_gripper_mm'], 'mm'):>24}   {three(p['object_in_base_mm'], 'mm'):>24}"
        )
    lines += ["", "5. Overhead cameras, in each robot's base frame (x forward, y left, z up)"]
    tops = {name: r["top_camera"] for name, r in robots.items() if "top_camera" in r}
    if not tops:
        lines.append(
            "   (no setup has its overhead camera calibrated: solve.py does it from a session)"
        )
    for name, t in tops.items():
        x, y, z = t["position_mm"]
        at = (
            f", at the table {t['looks_at_mm'][0]:+.0f}, {t['looks_at_mm'][1]:+.0f} mm"
            if "looks_at_mm" in t
            else ""
        )
        lines.append(
            f"   {name:{width}}position {x:+5.0f}, {y:+5.0f}, {z:+5.0f} mm   looks {t['down_deg']:.0f}° off straight down{at}"
            f"   {t['fov_deg']:.0f}° wide ({t['focal_px']:.0f} px)"
        )
    for (a, b), p in pairs.items():
        if "top_camera_mm" in p:
            lines.append(
                f"   {a} / {b}: cameras sit {p['top_camera_mm']:.0f} mm and {p['top_camera_deg']:.1f}° apart against their robots;"
                f" the same spot on the table lands {three(p['top_pixels'], 'px')} apart in their pictures"
            )
    lines += [
        "",
        "Not measured: pan and wrist-roll zeros (taken as LeRobot's on every arm), and differences in",
        "the arms' own geometry (every arm is fitted to the same CAD model).",
    ]
    return "\n".join(lines)


# ---- the picture


FIGURE_SIZE = (21.5, 9.6)  # inches


def attach_hover(fig, tips: list):
    """Notes that appear under the mouse. `tips` holds (axes, points (n, 2) in data coordinates,
    one text per point, cells): a point answers within a few millimetres of screen, or, as a cell
    of a matrix, anywhere within half a unit of it. Returns the function from a place on the
    figure (display pixels) to the text shown there, or None."""
    from matplotlib.transforms import IdentityTransform

    note = fig.text(
        0,
        0,
        "",
        transform=IdentityTransform(),
        fontsize=9,
        color=INK,
        linespacing=1.4,
        zorder=1000,
        visible=False,
        bbox={"boxstyle": "round,pad=0.5", "fc": "white", "ec": "#9c9c9c", "lw": 0.8},
    )

    def text_at(x: float, y: float) -> str | None:
        best, best_distance = None, 10 * fig.dpi / 72  # pixels: ten points of screen
        for ax, points, texts, cells in tips:
            if not ax.bbox.contains(x, y):
                continue
            if cells:
                here = ax.transData.inverted().transform((x, y))
                inside = np.flatnonzero(np.all(np.abs(points - here) < 0.5, axis=1))
                if len(inside):
                    return texts[inside[0]]
                continue
            distance = np.linalg.norm(ax.transData.transform(points) - (x, y), axis=1)
            nearest = int(np.argmin(distance))
            if distance[nearest] < best_distance:
                best, best_distance = texts[nearest], distance[nearest]
        return best

    def on_move(event):
        text = text_at(event.x, event.y)
        if text is None and not note.get_visible():
            return
        if text is not None:
            right, high = event.x > 0.75 * fig.bbox.width, event.y > 0.8 * fig.bbox.height
            note.set_text(text)
            note.set_position((event.x + (-14 if right else 14), event.y + (-14 if high else 14)))
            note.set_ha("right" if right else "left")
            note.set_va("top" if high else "bottom")
        note.set_visible(text is not None)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)
    return text_at


def figure(robots: list[Robot], result: dict, fig=None):
    """The picture. Drawn into `fig` when given (a window's figure, of FIGURE_SIZE), else into a
    new one that belongs to no window. In a window, the marks answer the mouse with their numbers:
    `fig.text_at(x, y)` is what is said at a place on the figure."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    names = [r.name for r in robots]
    colour = dict(zip(names, COLOURS))
    robot_of = dict(zip(names, robots))
    data, pairs, degrees = result["robots"], result["pairs"], result["degrees"]
    fig = fig or Figure(figsize=FIGURE_SIZE, facecolor="white")
    axes = fig.subplots(2, 4)
    tips = []

    def tip(ax, points, texts, cells=False):
        tips.append((ax, np.atleast_2d(np.asarray(points, float)), list(texts), cells))

    fig.subplots_adjust(left=0.045, right=0.985, top=0.86, bottom=0.07, wspace=0.28, hspace=0.42)
    fig.text(0.045, 0.955, "How alike are our arms?", fontsize=19, color=INK, weight="bold")
    fig.text(
        0.045,
        0.918,
        "The same LeRobot joint values, on each calibrated arm, against the simple model (zeros mid-range) and against each other. "
        f"{len(degrees)} working poses.",
        fontsize=10.5,
        color=MUTED,
    )
    for i, name in enumerate(names):  # one legend for the whole figure
        fig.patches.append(
            __import__("matplotlib.patches", fromlist=["Circle"]).Circle(
                (0.66 + 0.085 * i, 0.962), 0.005, transform=fig.transFigure, color=colour[name]
            )
        )
        fig.text(0.668 + 0.085 * i, 0.962, name, fontsize=10.5, color=INK, va="center")

    def dress(ax, title, subtitle=""):
        ax.set_title(
            title, loc="left", fontsize=12, color=INK, weight="bold", pad=22 if subtitle else 8
        )
        if subtitle:
            ax.text(0, 1.035, subtitle, transform=ax.transAxes, fontsize=9, color=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c2c2c2")
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)

    # A. where the difference comes from
    ax = axes[0, 0]
    dress(ax, "Joint zeros", "real angle minus LeRobot value; pan and roll are not measured")
    fitted = (1, 2, 3)
    for row, j in enumerate(fitted):
        ax.axhline(row, color=GRID, lw=1, zorder=0)
        for k, name in enumerate(names):
            y = row + (k - (len(names) - 1) / 2) * 0.16
            x = data[name]["zero_offsets_deg"][j]
            ax.plot([0, x], [y, y], color=colour[name], lw=2, solid_capstyle="round")
            ax.plot(x, y, "o", color=colour[name], ms=9, mec="white", mew=1.5)
            tip(
                ax,
                [x, y],
                [
                    (
                        f"{name}, {ARM_JOINTS[j]}\nreally at {x:+.2f}° when LeRobot says 0°\n"
                        f"zero at tick {robot_of[name].kinematics.joint_map.zero_ticks[j]:.0f}"
                    )
                ],
            )
            ax.annotate(
                f"{x:+.1f}°",
                (x, y),
                xytext=(8 if x >= 0 else -8, 0),
                textcoords="offset points",
                ha="left" if x >= 0 else "right",
                va="center",
                fontsize=8.5,
                color=INK,
            )
    ax.axvline(0, color="#c2c2c2", lw=1)
    ax.set_yticks(range(len(fitted)), [ARM_JOINTS[j] for j in fitted])
    ax.set_ylim(len(fitted) - 0.5, -0.5)
    reach = max(3.0, max(np.abs(data[n]["zero_offsets_deg"]).max() for n in names)) * 1.35
    ax.set_xlim(-reach, reach)
    ax.set_xlabel("degrees")

    # B. what that looks like: one pose, every arm
    ax = axes[0, 1]
    tcp = (fk(np.radians(degrees)) @ model().T_gripper_tcp)[:, :3, 3]
    pick = int(
        np.argmin(np.linalg.norm(tcp - [0.24, 0.0, 0.08], axis=1) + np.abs(degrees[:, 0]) / 500)
    )
    pose = degrees[pick]
    dress(
        ax,
        "One pose, every arm",
        "side view of the same joint values; grey dashes: the simple model",
    )
    simple, _ = skeleton(np.radians(pose), model().T_gripper_camera)
    ax.plot(simple[:, 0] * 100, simple[:, 2] * 100, "--", color="#9c9c9c", lw=2)
    said = ", ".join(f"{j} {v:+.0f}°" for j, v in zip(ARM_JOINTS, pose))
    tip(
        ax,
        simple[:, [0, 2]] * 100,
        [
            f"simple model\n{x * 100:.1f} cm forward, {z * 100:.1f} cm up\n{said}"
            for x, _, z in simple
        ],
    )
    for robot in robots:
        points, _ = skeleton(robot.angles(pose), robot.kinematics.T_gripper_camera)
        ax.plot(points[:, 0] * 100, points[:, 2] * 100, "-", color=colour[robot.name], lw=2)
        off = np.linalg.norm(points - simple, axis=1) * 1e3
        tip(
            ax,
            points[:, [0, 2]] * 100,
            [
                f"{robot.name}\n{x * 100:.1f} cm forward, {z * 100:.1f} cm up\n"
                f"{d:.0f} mm from the simple model's"
                for (x, _, z), d in zip(points, off)
            ],
        )
        ax.plot(
            points[-1, 0] * 100,
            points[-1, 2] * 100,
            "o",
            color=colour[robot.name],
            ms=8,
            mec="white",
            mew=1.5,
        )
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_aspect("equal")
    ax.set_xlabel("forward (cm)")
    ax.set_ylabel("up (cm)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)

    # C. each arm against the simple model, all poses
    ax = axes[0, 2]
    dress(
        ax,
        "Gripper against the simple model",
        "dot: median; line: to the 95th percentile; tick: worst pose",
    )
    for row, name in enumerate(names):
        s = data[name]["gripper_mm"]
        ax.plot(
            [s["median"], s["p95"]], [row, row], color=colour[name], lw=2, solid_capstyle="round"
        )
        ax.plot(s["max"], row, "|", color=colour[name], ms=12, mew=2)
        ax.plot(s["median"], row, "o", color=colour[name], ms=10, mec="white", mew=1.5)
        turn = data[name]["gripper_deg"]
        tip(
            ax,
            [[s[k], row] for k in ("median", "p95", "max")],
            [
                f"{name}, {what}\n{s[k]:.1f} mm from the simple model's tool point\n"
                f"turned {turn[k]:.1f}° ({what} over the poses)"
                for k, what in (("median", "median"), ("p95", "95th percentile"), ("max", "worst"))
            ],
        )
        ax.annotate(
            f"{s['median']:.0f} mm, {data[name]['gripper_deg']['median']:.1f}°",
            (s["median"], row),
            xytext=(0, 11),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color=INK,
        )
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.6)
    ax.set_xlim(0, max(10.0, max(data[n]["gripper_mm"]["max"] for n in names) * 1.1))
    ax.set_xlabel("distance between real and simple-model tool point (mm)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)

    ramp = LinearSegmentedColormap.from_list("blue", SEQUENTIAL)

    def matrix(ax, key, title, subtitle, unit, digits=0):
        dress(ax, title, subtitle)
        n = len(names)
        if not pairs:
            ax.axis("off")
            ax.text(
                0.5,
                0.5,
                "needs two calibrated arms",
                ha="center",
                va="center",
                color=MUTED,
                fontsize=11,
                transform=ax.transAxes,
            )
            return
        values = np.full((n, n), np.nan)
        for (a, b), p in pairs.items():
            values[names.index(a), names.index(b)] = values[names.index(b), names.index(a)] = p[
                key
            ]["median"]
        top = max(1e-9, np.nanmax(values))
        ax.imshow(values, cmap=ramp, vmin=0, vmax=top)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                pair = pairs.get((names[i], names[j])) or pairs[(names[j], names[i])]
                tip(
                    ax,
                    [j, i],
                    [
                        (
                            f"{names[i]} against {names[j]}\n"
                            f"median {pair[key]['median']:.{digits + 1}f} {unit}\n"
                            f"95 % of poses within {pair[key]['p95']:.{digits + 1}f} {unit}\n"
                            f"worst {pair[key]['max']:.{digits + 1}f} {unit}"
                        )
                    ],
                    cells=True,
                )
                dark = values[i, j] > 0.45 * top
                ax.text(
                    j,
                    i - 0.08,
                    f"{values[i, j]:.{digits}f} {unit}",
                    ha="center",
                    va="center",
                    fontsize=12,
                    color="white" if dark else INK,
                    weight="bold",
                )
                ax.text(
                    j,
                    i + 0.2,
                    f"95 %: {pair[key]['p95']:.{digits}f}",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if dark else INK,
                )
        ax.set_xticks(range(n), names)
        ax.set_yticks(range(n), names)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        for side in ax.spines.values():
            side.set_visible(False)

    # D. what transfers: arm against arm
    matrix(
        axes[1, 0],
        "gripper_mm",
        "Gripper, arm against arm",
        "same joint values on both: median distance between their tool points",
        "mm",
    )

    # E. what the cameras see
    ax = axes[1, 1]
    dress(
        ax,
        "The same view, through each wrist camera",
        f"a grid fixed to the gripper, {OBJECT_DEPTH * 100:.0f} cm ahead; cross: tip of the fixed jaw",
    )
    ax.add_patch(
        __import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (0, 0), 640, 480, fill=False, ec="#c2c2c2", lw=1
        )
    )
    cad = CameraIntrinsics.nominal()
    nominal = cad.project(camera_grid())
    ax.plot(nominal[:, 0], nominal[:, 1], "s", color="#9c9c9c", ms=5, mfc="none", label="CAD")
    tip(ax, nominal, [f"CAD camera\nseen at ({u:.0f}, {v:.0f}) px" for u, v in nominal])
    for name in names:
        if "pixels" not in data[name]:
            continue
        ax.plot(
            data[name]["pixels"][:, 0],
            data[name]["pixels"][:, 1],
            "o",
            color=colour[name],
            ms=6,
            mec="white",
            mew=1,
        )
        ax.plot(*data[name]["jaw_tip_px"], "+", color=colour[name], ms=14, mew=2.5)
        seen = data[name]["pixels"]
        tip(
            ax,
            seen,
            [
                f"{name}\nseen at ({u:.0f}, {v:.0f}) px\n"
                f"{np.hypot(u - a, v - b):.0f} px from where the CAD camera sees it"
                for (u, v), (a, b) in zip(seen, nominal)
            ],
        )
        u, v = data[name]["jaw_tip_px"]
        tip(ax, [u, v], [f"{name}\ntip of the fixed jaw at ({u:.0f}, {v:.0f}) px"])
    ax.text(
        0,
        560,
        "grey squares: where the CAD model's camera would see it",
        fontsize=8.5,
        color=MUTED,
        va="center",
    )
    ax.set_xlim(-140, 780)
    ax.set_ylim(600, -100)
    ax.set_aspect("equal")
    ax.set_xlabel("pixels")

    # F. what that does to a detected object
    matrix(
        axes[1, 2],
        "object_in_base_mm",
        "A detected object, arm against arm",
        "same picture, same joint values: how far apart the arms place it",
        "mm",
    )

    # G. where the overhead cameras are
    tops = {name: data[name]["top_camera"] for name in names if "top_camera" in data[name]}

    def none_calibrated(ax):
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "no overhead camera calibrated",
            ha="center",
            va="center",
            color=MUTED,
            fontsize=11,
            transform=ax.transAxes,
        )

    ax = axes[0, 3]
    dress(
        ax,
        "Overhead cameras",
        "side view, each in its robot's base frame; line: where it looks",
    )
    if tops:
        points, _ = skeleton(np.radians(pose), model().T_gripper_camera)
        ax.plot(points[:, 0] * 100, points[:, 2] * 100, "--", color="#9c9c9c", lw=2)
        for row, (name, t) in enumerate(tops.items()):
            x, y, z = t["position_mm"] / 10
            if "looks_at_mm" in t:
                ax.plot([x, t["looks_at_mm"][0] / 10], [z, 0], color=colour[name], lw=1.5)
            ax.plot(x, z, "s", color=colour[name], ms=10, mec="white", mew=1.5)
            tip(
                ax,
                [x, z],
                [
                    (
                        f"{name}, overhead camera\n{x * 10:+.0f} mm forward, {y * 10:+.0f} mm left, "
                        f"{z * 10:.0f} mm up\n{t['down_deg']:.1f}° off straight down\n"
                        f"focal length {t['focal_px']:.0f} px, {t['fov_deg']:.0f}° wide"
                    )
                ],
            )
            ax.text(
                0.03,
                0.96 - 0.065 * row,
                f"{name}: {x:+.0f} cm forward, {y:+.0f} left, {z:.0f} up; {t['down_deg']:.0f}° off straight down",
                transform=ax.transAxes,
                fontsize=8.5,
                color=colour[name],
                va="top",
            )
        ax.axhline(0, color="#c2c2c2", lw=1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.15)
        ax.set_ylim(-2, 1.45 * max(t["position_mm"][2] for t in tops.values()) / 10)
        ax.set_xlabel("forward (cm)")
        ax.set_ylabel("up (cm)")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    else:
        none_calibrated(ax)

    # H. what they see of the table
    ax = axes[1, 3]
    dress(
        ax,
        "The table, through each overhead camera",
        "the same spots in front of each robot; ring: nearest it, on its right",
    )
    if tops:
        width, height = (
            max(t["size"][0] for t in tops.values()),
            max(t["size"][1] for t in tops.values()),
        )
        ax.add_patch(
            __import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (0, 0), width, height, fill=False, ec="#c2c2c2", lw=1
            )
        )
        for name, t in tops.items():
            ax.plot(
                t["pixels"][:, 0],
                t["pixels"][:, 1],
                "o",
                color=colour[name],
                ms=6,
                mec="white",
                mew=1,
            )
            ax.plot(*t["pixels"][0], "o", color=colour[name], ms=13, mfc="none", mew=1.5)
            tip(
                ax,
                t["pixels"],
                [
                    f"{name}\nthe spot {x * 100:.0f} cm ahead, {y * 100:+.0f} cm left of the base\n"
                    f"seen at ({u:.0f}, {v:.0f}) px"
                    for (x, y, _), (u, v) in zip(table_grid(), t["pixels"])
                ],
            )
        ax.set_xlim(-0.22 * width, 1.22 * width)
        ax.set_ylim(1.25 * height, -0.2 * height)
        ax.set_aspect("equal")
        ax.set_xlabel("pixels")
    else:
        none_calibrated(ax)
    fig.text_at = attach_hover(fig, tips)
    return fig


def screen_size(fig) -> tuple[int, int] | None:
    """The screen the figure's window is on, in pixels, where the window toolkit tells."""
    window = getattr(fig.canvas.manager, "window", None)
    try:
        if hasattr(window, "winfo_screenwidth"):  # Tk
            return window.winfo_screenwidth(), window.winfo_screenheight()
        if hasattr(window, "screen"):  # Qt
            area = window.screen().availableGeometry()
            ratio = window.devicePixelRatioF()
            return int(area.width() * ratio), int(area.height() * ratio)
    except Exception:  # noqa: BLE001  an unknown toolkit: the caller keeps its default
        return None
    return None


def fit_to_window(fig) -> None:
    """Makes the picture scale with its window: text, lines and dots grow and shrink with it, as
    if the whole sheet were stretched, instead of staying the size they were first drawn at."""

    def on_resize(event):
        width, height = event.width, event.height  # pixels
        if width < 50 or height < 50:
            return
        dpi = min(width / FIGURE_SIZE[0], height / FIGURE_SIZE[1])
        if abs(dpi - fig.dpi) < 0.01 * fig.dpi:
            return
        # The same pixels, as more (or fewer) dots per inch of a sheet that stays FIGURE_SIZE in
        # its tighter direction: setting the size first keeps the window from being resized back.
        fig.set_size_inches(width / dpi, height / dpi, forward=False)
        fig.set_dpi(dpi)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("resize_event", on_resize)


def open_window():
    """A figure in a window on the screen, or None (with a word why) where there is no screen.
    The window starts at most of the screen and the picture scales with it (fit_to_window)."""
    try:
        import matplotlib.pyplot as plt

        fig = plt.figure("How alike are our arms?", figsize=FIGURE_SIZE, dpi=64, facecolor="white")
    except Exception as e:  # noqa: BLE001  no display or no toolkit: still save the picture
        print(f"no window ({type(e).__name__}: {e}); the picture is saved only")
        return None
    if plt.get_backend().lower() == "agg":  # what matplotlib falls back to without a screen
        plt.close(fig)
        print("no screen to open a window on; the picture is saved only")
        return None
    screen = screen_size(fig)
    if screen:
        # Matplotlib draws in points at the figure's dots per inch, and does not learn the
        # screen's from Tk: at a fixed number a 5K monitor gets hairlines and tiny text.
        fig.set_dpi(min(0.85 * screen[0] / FIGURE_SIZE[0], 0.8 * screen[1] / FIGURE_SIZE[1]))
    fit_to_window(fig)
    return fig


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("setups", nargs="*", help="setup names (default: every calibrated setup)")
    parser.add_argument("--poses", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUTPUTS / "compare" / "comparison.png")
    parser.add_argument(
        "--no-show", action="store_true", help="only save the picture, do not open a window"
    )
    args = parser.parse_args()
    names = args.setups or calibrated_setups()
    if not names:
        print("no setup has a kinematics file yet: calibrate an arm first (see the README)")
        return 1
    if len(names) > len(COLOURS):
        print(f"at most {len(COLOURS)} arms in one picture: name the ones to compare")
        return 1
    try:
        robots = [load_robot(name) for name in names]
    except ConfigError as e:
        print(e)
        return 1
    result = compare(robots, args.poses, args.seed)
    print(report(result))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    window = None if args.no_show else open_window()
    fig = figure(robots, result, window)
    fig.savefig(args.out, dpi=120)
    print(f"\npicture: {relative(args.out)}")
    if window is not None:
        import matplotlib.pyplot as plt

        print("close the window to end")
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
