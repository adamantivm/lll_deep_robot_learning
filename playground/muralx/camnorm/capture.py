"""Interactive capture of a calibration folder on a real rig (terminal prompts; no display needed).

Never moves the arm: joints are only read (the arm is posed by hand, torque off). Each shot is checked on the spot
(corners found, lens coverage) and a preview with the detections is written to ``<out>/preview.jpg`` so you can
watch it in the editor.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import board as board_mod
from . import camera_lock
from .folder import write_meta, write_rgb
from .session import grab
from .spec import BoardSpec

GRID = (4, 3)  # lens coverage cells (columns, rows)


class JointReader:
    """Read-only joint positions (LeRobot degrees) from an SO-100/101 follower: opens the bus and reads, nothing else."""

    def __init__(self, port: str, robot_id: str):
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

        self.robot = SOFollower(SOFollowerRobotConfig(port=port, id=robot_id, cameras={}, use_degrees=True))
        if not self.robot.calibration:
            raise RuntimeError(f"no LeRobot calibration for robot id {robot_id!r}; run lerobot-calibrate first")
        self.robot.bus.connect()

    def read(self) -> dict[str, float]:
        pos = self.robot.bus.sync_read("Present_Position")
        return {f"{k}.pos": float(v) for k, v in pos.items()}

    def close(self) -> None:
        self.robot.bus.disconnect(disable_torque=False)  # leave the motors exactly as they were


class ManualJoints:
    def read(self) -> dict[str, float]:
        names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
        vals = input(f"  joint readings ({', '.join(names)}), degrees, space separated: ").split()
        if len(vals) != 6:
            raise ValueError("need 6 numbers")
        return {f"{n}.pos": float(v) for n, v in zip(names, vals)}

    def close(self) -> None:
        pass


def _ask(msg: str) -> str:
    return input(f"\n{msg}\n  [Enter] capture, [d] done, [s] skip: ").strip().lower()


def _preview(out: Path, img: np.ndarray, px: np.ndarray, text: str) -> None:
    vis = img.copy()
    for p in px:
        cv2.circle(vis, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
    cv2.putText(vis, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imwrite(str(out / "preview.jpg"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))


def _coverage(cells: np.ndarray) -> str:
    return "\n".join("    " + " ".join("#" if c else "." for c in row) for row in cells)


def capture(out: str | Path, rig: str, top: str, wrist: str, joints, board: BoardSpec | None = None,
            min_corners: int = 12, min_views: int = 12, lock: bool = True, profile_wrist_pose=None) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    board = board or BoardSpec()
    devices = {"top": top, "wrist": wrist}
    meta: dict[str, Any] = {"rig": rig, "devices": devices, "size": [640, 480], "controls": {}, "unlocked": {}}

    if lock:
        print("Locking camera controls (point both cameras at the scene they will see, in normal light) ...")
        for cam, dev in devices.items():
            meta["controls"][cam], meta["unlocked"][cam] = camera_lock.lock(dev)
            print(f"  {cam}: locked {len(meta['controls'][cam])} controls; not lockable: {meta['unlocked'][cam] or '-'}")

    for cam, dev in devices.items():
        d = out / f"intrinsics_{cam}"
        d.mkdir(exist_ok=True)
        cells = np.zeros(GRID[::-1], bool)
        n = len(list(d.glob("*.png")))
        print(f"\n== Lens calibration, {cam} camera: hold the sheet flat at varied angles and distances; cover every "
              f"part of the image (corners too). Need {min_views}+ views.")
        while True:
            a = _ask(f"{cam}: view {n + 1}")
            if a == "d" and n >= min_views:
                break
            if a in ("d", "s"):
                if a == "s":
                    break
                print(f"  only {n} views; need {min_views}")
                continue
            img = grab(dev)
            ids, px = board_mod.detect(img, board)
            _preview(out, img, px, f"{cam} view: {len(ids)} corners")
            if len(ids) < min_corners:
                print(f"  {len(ids)} corners (need {min_corners}): not kept. Less tilt, less blur, more light?")
                continue
            write_rgb(d / f"{n:02d}.png", img)
            n += 1
            for x, y in px:
                cells[min(int(y / 480 * GRID[1]), GRID[1] - 1), min(int(x / 640 * GRID[0]), GRID[0] - 1)] = True
            print(f"  kept ({len(ids)} corners). Image coverage so far:\n{_coverage(cells)}")

    print("\n== Sheet. Put the arm in its START pose (folded, as at the start of every episode), lay the sheet "
          "in the template hugging the base, and the colour card in its outline.")
    while True:
        _ask("start pose + sheet")
        img = grab(top)
        ids, px = board_mod.detect(img, board)
        _preview(out, img, px, f"top sheet: {len(ids)} corners")
        if len(ids) >= min_corners:
            write_rgb(out / "sheet_top.png", img)
            meta["joints_start"] = joints.read()
            break
        print(f"  {len(ids)} corners; the arm may be covering the sheet")

    hint = f" Profile's pose: {json.dumps(profile_wrist_pose)}" if profile_wrist_pose else ""
    print(f"\n== Wrist. Move the arm so the wrist camera sees the sheet and the colour card.{hint}")
    while True:
        _ask("wrist pose")
        img = grab(wrist)
        ids, px = board_mod.detect(img, board)
        _preview(out, img, px, f"wrist sheet: {len(ids)} corners")
        if len(ids) >= min_corners:
            write_rgb(out / "sheet_wrist.png", img)
            meta["joints_wrist"] = joints.read()
            if profile_wrist_pose:
                dev_deg = max(abs(meta["joints_wrist"][k] - v) for k, v in profile_wrist_pose.items()
                              if not k.startswith("gripper"))
                print(f"  {dev_deg:.1f} deg from the profile's pose")
            break
        print(f"  {len(ids)} corners; tilt the wrist further towards the sheet")

    print("\n== Background. REMOVE the sheet, the card and any task objects from the table. Then pose the arm in "
          "several positions so every bit of the table is seen without the arm at least twice: start (folded), far "
          "left, far right, raised, ... (5-8 poses).")
    poses = out / "poses"
    poses.mkdir(exist_ok=True)
    readings = []
    while True:
        a = _ask(f"background pose {len(readings) + 1}")
        if a == "d" and len(readings) >= 3:
            break
        if a in ("d", "s"):
            print("  need at least 3 poses")
            continue
        img = grab(top)
        write_rgb(poses / f"{len(readings)}_top.png", img)
        readings.append(joints.read())
        _preview(out, img, np.zeros((0, 2)), f"pose {len(readings)}")
    (poses / "joints.json").write_text(json.dumps(readings, indent=1))
    write_meta(out, meta)
    print(f"\nCaptured to {out}. Next: python -m camnorm calibrate --capture {out} ...")
    return out
