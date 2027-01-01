"""Calibrate from a collection session, or check the present calibration against it. Does not touch
the robot: it only reads session folders, and can be run again with other options.

    python shared/robot_calibration/solve.py outputs/robot_calibration/<setup>/<session>
    python shared/robot_calibration/solve.py <session> --check        # report only, write nothing

It fits the joint zeros (shoulder_lift, elbow_flex, wrist_flex), the wrist camera and where the sheet
lay, and reports how far the tool point is from where the setup's present files say it is. Where
the session has an overhead camera, its focal length and its pose in the robot's base frame are
fitted from what it saw of the sheet.
Without --check it writes into the session folder: report.txt, solution.json, diagnostics.png,
jaw_check.png (the fitted camera's idea of where the jaw tip is, drawn into six pictures),
top_check.png (the fitted arm drawn into six of the overhead camera's pictures) and candidate
LeRobot calibration files. Nothing in setups/ changes until apply.py is run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _lerobot_io import (
    ARM_JOINTS,
    candidate,
    format_impact,
    impact,
    load_calibration,
    save_calibration,
)
from _planner import describe_sheet, skeleton
from _session import Session, relative, top_detections
from _solver import FitOptions, FixedCameraFit, Solution, fit_fixed_camera, solve
from kinematics import Kinematics, invert, model, pose_vector

sys.path.insert(0, str(HERE.parent / "lego_box"))
from common import REST_POSE, ConfigError, load_config


def stat(entry: dict | None, unit: str = "mm", digits: int = 1) -> str:
    if not entry or not entry.get("n"):
        return "-"
    return f"{entry['median']:.{digits}f} / {entry['p95']:.{digits}f} / {entry['max']:.{digits}f} {unit}"


def report(
    solution: Solution,
    cfg,
    board,
    sessions: list[Session],
    n_views: int,
    check: bool,
    pan_from_board: bool,
    top: FixedCameraFit | str | None = None,
) -> str:
    kin, ref, m = solution.kinematics, solution.reference, solution.metrics
    lines = [
        f"SO-101 kinematic {'check' if check else 'calibration'}: setup {cfg.setup}, arm {cfg.robot_id}",
        "sessions: " + ", ".join(relative(s.folder) for s in sessions),
        f"views: {len(solution.used)} used of {n_views}",
        "",
        "Wrist camera",
    ]
    K, dist = kin.intrinsics.K, kin.intrinsics.dist
    source = (
        f"fitted from {solution.intrinsics_views} views, {solution.intrinsics_rms_px:.2f} px RMS"
        if solution.intrinsics_fitted
        else "taken from the setup's kinematics file"
    )
    lines += [
        f"  intrinsics ({source}): fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}  distortion {np.round(dist, 4).tolist()}",
    ]
    mount = pose_vector(invert(model().T_gripper_camera) @ kin.T_gripper_camera)
    lines.append(
        f"  mounting against the CAD model: turned {np.degrees(np.linalg.norm(mount[:3])):.1f}°, shifted {np.linalg.norm(mount[3:]) * 1e3:.1f} mm"
    )
    lines.append(f"  corner reprojection after the fit: {solution.reprojection_rms_px:.2f} px RMS")
    lines += ["", *top_camera_lines(top, ref)]

    lines += ["", "Joint directions (model angle against ticks)"]
    signs = "  ".join(f"{j} {'+' if s > 0 else '-'}" for j, s in zip(ARM_JOINTS, solution.signs))
    searched = (
        ""
        if np.isnan(solution.sign_margin)
        else f"   (searched: the next-best combination fits {solution.sign_margin:.0f}x worse)"
    )
    lines.append(f"  {signs}{searched}")

    lines += ["", "Joint zeros: what to add to the angle the present calibration gives"]
    lines.append(
        f"  {'joint':14} {'correction':>10} {'± 1σ':>7}  {'95 % interval':>17}  {'zero tick':>20}  {'unexplained per view':>20}"
    )
    for i, joint in enumerate(ARM_JOINTS):
        fitted = i in (1, 2, 3) or (i == 0 and pan_from_board)
        latent = m["latent_rms_deg"][joint]
        if fitted:
            low, high = solution.zero_interval_deg[i]
            lines.append(
                f"  {joint:14} {solution.zero_offsets_deg[i]:+9.2f}° {solution.zero_std_deg[i]:6.2f}°  [{low:+7.2f}, {high:+7.2f}]°"
                f"  {ref.joint_map.zero_ticks[i]:8.1f} -> {kin.joint_map.zero_ticks[i]:8.1f}  {latent:18.2f}°"
            )
        else:
            lines.append(
                f"  {joint:14} {'kept':>10} {'':7}  {'':17}  {ref.joint_map.zero_ticks[i]:8.1f} {'':11}  {latent:18.2f}°"
            )
    lines.append(
        "  pan and wrist_roll zeros are kept: the data cannot tell them from a turned sheet / a turned camera."
    )
    if pan_from_board:
        lines.append(
            "  --pan-from-board: the pan zero above assumes the sheet lies square to the robot."
        )

    lines += [
        "",
        "Tool point: how far it is from where a calibration says (median / 95 % / worst), and the gripper's rotation",
    ]
    rows = [
        ("present calibration, against the camera", "reference_vs_camera"),
        ("fitted calibration, on poses left out of the fit", "fitted_vs_camera_held_out"),
        ("present against fitted (the systematic part)", "reference_vs_fitted"),
    ]
    for label, key in rows:
        entry = m.get(key)
        if entry:
            lines.append(
                f"  {label:50} {stat(entry['tcp_mm']):>24}   {stat(entry['rotation_deg'], '°', 2)}"
            )
    lines.append(
        "  The second row is what remains after calibration: camera noise plus what the encoders do not see."
    )

    if "droop" in m:
        d = m["droop"]
        lines += ["", "Servo droop: where the arm was told to go against where it went"]
        lines.append(f"  tool point {stat(d['tcp_mm'])}")
        lines.append(
            "  per joint, mean / worst: "
            + ", ".join(
                f"{j} {d['joint_deg_mean'][j]:.1f}/{d['joint_deg_max'][j]:.1f}°" for j in ARM_JOINTS
            )
        )
    if "repeatability" in m:
        r = m["repeatability"]
        lines += [
            "",
            f"Repeatability ({r['revisited_poses']} poses reached twice): tool point within {stat(r['tcp_mm'])} of their mean",
        ]

    sheet = describe_sheet(board, solution.T_base_board)
    lines += [
        "",
        "Sheet as found",
        (
            f"  ROBOT SIDE edge {sheet['gap_mm']:.1f} mm in front of the runners under the base, "
            f"its middle {sheet['lateral_mm']:+.1f} mm to the robot's left, turned {sheet['yaw_deg']:+.2f}°, "
            f"{sheet['height_mm']:+.1f} mm above the base's underside, tilted {sheet['tilt_deg']:.2f}°"
        ),
    ]
    if board.two_pages and solution.page_views:
        (dx, dy, angle), std = board.page_offset, solution.page_std
        lines.append(
            f"  FAR page (1) against the NEAR one (2), from where the X marks put it: "
            f"{dx * 1e3:+.2f} mm to the right, {dy * 1e3:+.2f} mm towards the robot, turned "
            f"{np.degrees(angle):+.3f}° clockwise seen from above "
            f"(±{std[0] * 1e3:.2f} mm, ±{std[1] * 1e3:.2f} mm, ±{np.degrees(std[2]):.3f}°; "
            f"from {solution.page_views} pictures that show both pages)"
        )
    elif board.two_pages:
        lines.append(
            "  FAR page (1) against the NEAR one (2): not measured, too few pictures show enough of "
            "both pages. They are taken to lie as the X marks put them."
        )
    if not pan_from_board:
        lines.append(
            f"  If the sheet was laid square to the robot, the pan zero is off by {sheet['yaw_deg']:+.2f}° (--pan-from-board applies that)."
        )
    return "\n".join(lines)


def top_camera_lines(top: FixedCameraFit | str | None, reference: Kinematics) -> list[str]:
    """The report's words on the overhead camera. `top` is its fit, or why there is none."""
    lines = ["Overhead camera"]
    if not isinstance(top, FixedCameraFit):
        lines.append(f"  not fitted: {top or 'the session has no overhead camera'}")
        if reference.top_camera is not None:
            lines.append("  the one in the setup's kinematics file is kept as it is")
        return lines
    camera = top.camera
    K, T = camera.intrinsics.K, camera.T_base_camera
    x, y, z = T[:3, 3] * 1e3
    fov = np.degrees(2 * np.arctan(camera.intrinsics.size[0] / 2 / K[0, 0]))
    down = np.degrees(np.arccos(np.clip(-T[2, 2], -1.0, 1.0)))
    lines += [
        f"  seen in {top.frames} pictures, {top.points} points of the sheet, {top.rms_px:.2f} px RMS",
        f"  focal length {K[0, 0]:.0f} ± {top.focal_std_px:.0f} px ({fov:.0f}° wide). Image centre and lens distortion are not fitted:",
        "    one view of a flat sheet cannot tell them from the camera's pose (centre of the image, no distortion).",
        f"  position in the base frame: {x:+.0f} mm forward, {y:+.0f} mm left, {z:+.0f} mm up (± {top.position_std_mm:.0f} mm, along its line of sight)",
        f"  looks {down:.1f}° off straight down, {top.tilt_deg:.1f}° off square to the sheet",
        "  It is placed through the sheet: an error in where the arm's fit found the sheet moves it by as much.",
    ]
    if not top.focal_decided:
        lines.append(
            "  WARNING: the camera looks too squarely at the sheet to tell its focal length from its height:"
            " tilt the camera, or prop the sheet up at an angle for one session."
        )
    if reference.top_camera is not None:
        was = invert(reference.top_camera.T_base_camera) @ T
        lines.append(
            f"  against the setup's kinematics file: moved {np.linalg.norm(was[:3, 3]) * 1e3:.0f} mm,"
            f" turned {np.degrees(np.linalg.norm(pose_vector(was)[:3])):.1f}°,"
            f" focal length {K[0, 0] - reference.top_camera.intrinsics.K[0, 0]:+.0f} px"
        )
    return lines


def top_check(kinematics: Kinematics, session: Session, path: Path) -> None:
    """Six of the overhead camera's pictures with the fitted arm drawn into them: the joints from
    the base to the tip of the fixed jaw, and the base frame's axes (x red, y green, 10 cm). This
    involves no sheet at the moment of the picture: lines that lie on the arm in every picture say
    that the overhead camera, the joint zeros and the pan zero agree."""
    import cv2

    camera = kinematics.top_camera
    records = [r for r in session.records() if r.get("top") is not None]
    tiles = []
    for record in records[:: max(1, len(records) // 6)][:6]:
        image = cv2.imread(str(session.folder / "images" / f"{record['name']}_top.png"))
        if image is None:
            continue
        ticks = np.array([record["ticks"][j] for j in ARM_JOINTS], float)
        joints, _ = skeleton(kinematics.joint_map.angles(ticks), kinematics.T_gripper_camera)
        line = np.round(camera.pixels(joints)).astype(np.int32)
        cv2.polylines(image, [line], False, (0, 255, 255), 2, cv2.LINE_AA)
        for point in line[:-1]:
            cv2.circle(image, tuple(point.tolist()), 4, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.drawMarker(image, tuple(line[-1].tolist()), (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
        axes = np.round(camera.pixels(np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0.0]])))
        origin = tuple(axes[0].astype(int).tolist())
        cv2.line(image, origin, tuple(axes[1].astype(int).tolist()), (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(image, origin, tuple(axes[2].astype(int).tolist()), (0, 200, 0), 2, cv2.LINE_AA)
        cv2.putText(image, record["name"], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(image)
    if len(tiles) == 6:
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def diagnostics(solution: Solution, names: list[str], path: Path) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 6))
    top, bottom = fig.subplots(2, 1, sharex=True)
    x = np.arange(len(names))
    for i, joint in enumerate(ARM_JOINTS):
        top.plot(x, solution.latent_deg[:, i], ".-", lw=0.6, label=joint)
    top.axhline(0, color="gray", lw=0.5)
    top.set_ylabel("unexplained joint deviation (°)")
    top.legend(ncol=5, fontsize=8)
    bottom.bar(x, solution.metrics.get("view_rms_px", np.zeros(len(names))))
    bottom.set_ylabel("corner error per view (px)")
    bottom.set_xticks(x)
    bottom.set_xticklabels(names, rotation=90, fontsize=6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def jaw_check(kinematics: Kinematics, session: Session, names: list[str], path: Path) -> None:
    """Six wrist pictures with a cross where the fitted camera says the tip of the fixed jaw is.
    The jaw is bolted to the camera's own link, so this involves no joint and no sheet: a cross
    that sits on the jaw tip in every picture says the camera mount and the lens are right."""
    import cv2

    tip = invert(kinematics.T_gripper_camera) @ np.r_[model().tip_in_gripper, 1.0]
    u, v = kinematics.intrinsics.project(tip[:3])
    tiles = []
    for name in names[:: max(1, len(names) // 6)][:6]:
        image = cv2.imread(str(session.folder / "images" / f"{name}_wrist.png"))
        if image is None:
            continue
        cv2.drawMarker(image, (round(u), round(v)), (0, 0, 255), cv2.MARKER_CROSS, 28, 2)
        cv2.putText(image, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(image)
    if len(tiles) == 6:
        cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "sessions", type=Path, nargs="+", help="session folder(s) written by collect.py"
    )
    parser.add_argument("--check", action="store_true", help="report only: write nothing")
    parser.add_argument(
        "--setup", help="setup to compare with (default: the one the session was collected on)"
    )
    parser.add_argument(
        "--lens", choices=("k2", "k3", "rational"), default="k2", help="lens distortion model"
    )
    parser.add_argument(
        "--keep-intrinsics",
        action="store_true",
        help="use the camera intrinsics of the setup's kinematics file",
    )
    parser.add_argument(
        "--pan-from-board",
        action="store_true",
        help="trust the sheet to lie square to the robot and set the pan zero from it",
    )
    parser.add_argument(
        "--sigma-joint",
        type=float,
        default=0.3,
        help="expected unexplained joint deviation per view, degrees",
    )
    parser.add_argument("--no-markers", action="store_true", help="use chessboard corners only")
    parser.add_argument(
        "--with-wiggles",
        action="store_true",
        help="also use the wiggle views (eleven views of one pose)",
    )
    parser.add_argument(
        "--bootstrap", type=int, default=100, help="refits for the uncertainty (default 100)"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    try:
        sessions = [Session.open(folder) for folder in args.sessions]
        cfg = load_config(args.setup or sessions[0].meta["setup"])
    except (FileNotFoundError, ConfigError) as e:
        print(e)
        return 1
    first = sessions[0]
    if any(
        s.meta["board"] != first.meta["board"] or s.meta["image_size"] != first.meta["image_size"]
        for s in sessions
    ):
        print("the sessions differ in target or image size: solve them separately")
        return 1
    calibration = load_calibration(cfg.calibration_file)
    # Ticks only mean the same thing while the servos' homing offsets are the same.
    for s in sessions:
        then = {m: c["homing_offset"] for m, c in s.meta["lerobot_calibration"].items()}
        now = {m: c.homing_offset for m, c in calibration.items()}
        if then != now:
            print(
                f"{relative(s.folder)} was collected with other homing offsets than {relative(cfg.calibration_file)} holds: its ticks no longer apply"
            )
            return 1
    reference = Kinematics.for_setup(cfg)
    if args.keep_intrinsics and reference.intrinsics is None:
        print("--keep-intrinsics: the setup has no kinematics file with camera intrinsics yet")
        return 1

    skip = () if args.with_wiggles else ("wiggle",)
    views = [v for s in sessions for v in s.views(skip)]
    board = first.board
    options = FitOptions(sigma_joint_deg=args.sigma_joint, use_markers=not args.no_markers)
    try:
        solution = solve(
            board,
            views,
            first.size,
            reference,
            options,
            intrinsics=reference.intrinsics if args.keep_intrinsics else None,
            lens=args.lens,
            search_signs=not reference.calibrated,
            bootstrap=args.bootstrap,
            folds=5,
            seed=args.seed,
            pan_from_board=args.pan_from_board,
        )
    except ValueError as e:
        print(f"cannot solve: {e}")
        return 1
    board = solution.board  # the two pages as the pictures show them to lie
    # The overhead camera: it saw the sheet from one place all along (wiggle views included).
    top: FixedCameraFit | str | None = None
    seen, top_size = top_detections(sessions)
    if seen:
        try:
            top = fit_fixed_camera(board, seen, top_size, solution.T_base_board, options)
        except ValueError as e:
            top = str(e)
    if isinstance(top, FixedCameraFit):
        top.camera.info = {
            "sessions": [relative(s.folder) for s in sessions],
            "frames": top.frames,
            "reprojection_rms_px": round(top.rms_px, 3),
            "focal_std_px": round(top.focal_std_px, 2),
            "position_std_mm": round(top.position_std_mm, 2),
            "fitted": "one focal length and the pose; image centre and distortion assumed",
        }
        solution.kinematics.top_camera = top.camera
    else:
        solution.kinematics.top_camera = reference.top_camera
    text = report(solution, cfg, board, sessions, len(views), args.check, args.pan_from_board, top)
    if any(s.meta.get("sheet_shift_px") and s.meta["sheet_shift_px"] > 2.5 for s in sessions):
        text += "\n\nWARNING: the overhead camera saw the sheet move during collection. If it was bumped, these numbers are not to be trusted."

    zero_ticks = dict(zip(ARM_JOINTS, solution.kinematics.joint_map.zero_ticks.tolist()))
    tables = {}
    for limits in ("shrink", "extend"):
        try:
            tables[limits] = candidate(calibration, zero_ticks, limits)
        except ValueError as e:
            text += f"\n\nA LeRobot file with limits '{limits}' is not possible: {e}"
    text += "\n\nA LeRobot calibration file with these zeros (LeRobot can only put zero halfway between the limits):"
    for limits, new in tables.items():
        what = (
            "pull a limit in: travel is lost, nothing can be driven past an end stop"
            if limits == "shrink"
            else "push a limit out: no travel lost, but that limit then lies beyond the recorded end stop"
        )
        text += f"\n '{limits}' ({what})\n" + format_impact(impact(calibration, new, REST_POSE))
    text += "\n  'reads' is how much higher the same pose reads in LeRobot degrees afterwards: recordings made before are off by that much."
    if not np.all(solution.signs > 0):
        text += "\n  NOTE: a joint turns against the model's direction. LeRobot's degrees keep their sign for it; only the kinematics file knows."
    print(text)

    if args.check:
        return 0
    folder = first.folder
    solution.kinematics.info = {
        "sessions": [relative(s.folder) for s in sessions],
        "views": len(solution.used),
        "zero_std_deg": dict(
            zip(ARM_JOINTS, np.nan_to_num(solution.zero_std_deg).round(3).tolist())
        ),
        "reprojection_rms_px": round(solution.reprojection_rms_px, 3),
        "held_out_tcp_mm": solution.metrics.get("fitted_vs_camera_held_out", {}).get("tcp_mm"),
        "pan_from_board": args.pan_from_board,
    }
    (folder / "report.txt").write_text(text + "\n")
    (folder / "solution.json").write_text(
        json.dumps(
            {
                "kinematics": solution.kinematics.to_json(),
                "T_base_board": np.round(solution.T_base_board, 9).tolist(),
                "page_offset": {
                    "what": "the FAR page against the NEAR one, from where the alignment marks "
                    "put it: dx, dy in metres (board frame), angle in radians, about the middle "
                    "of the joint line",
                    "value": np.round(board.page_offset, 7).tolist(),
                    "std": np.round(solution.page_std, 7).tolist(),
                    "pictures": solution.page_views,
                },
                "zero_offsets_deg": dict(
                    zip(ARM_JOINTS, solution.zero_offsets_deg.round(4).tolist())
                ),
                "metrics": solution.metrics,
                "views_used": [views[i].name for i in solution.used],
            },
            indent=2,
        )
        + "\n"
    )
    for limits, new in tables.items():
        save_calibration(folder / "candidate" / limits / f"{cfg.robot_id}.json", new)
    diagnostics(solution, [views[i].name for i in solution.used], folder / "diagnostics.png")
    jaw_check(
        solution.kinematics, first, [v.name for v in first.views(skip)], folder / "jaw_check.png"
    )
    if isinstance(top, FixedCameraFit):
        top_check(solution.kinematics, first, folder / "top_check.png")
    print(
        f"\nwritten: {relative(folder / 'report.txt')}, solution.json, diagnostics.png, jaw_check.png,"
        f"{' top_check.png,' if isinstance(top, FixedCameraFit) else ''} candidate/"
    )
    print(f"to use it:  python shared/robot_calibration/apply.py {relative(folder)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
