"""Drive the SO-101 follower with the keyboard.

Usage:  python teleop_keyboard.py

Values on a -100..100 scale (gripper 0..100), clipped to the calibrated range.
Starts from the arm's current position: no jump.
"""
import curses
import time
from pathlib import Path

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT, ROBOT_ID = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00", "my_follower"
# Calibration versioned in the repo (in the devcontainer HF_HOME is a separate volume)
CALIB_DIR = Path(__file__).resolve().parents[3] / "setups/julian_desk/calibration/robots/so_follower"
STEP = 2.0  # units per key press (out of 200 for the full range)

# joint: (key +, key -, min, max)
KEYS = {
    "shoulder_pan":  ("q", "a", -100, 100),
    "shoulder_lift": ("w", "s", -100, 100),
    "elbow_flex":    ("e", "d", -100, 100),
    "wrist_flex":    ("r", "f", -100, 100),
    "wrist_roll":    ("t", "g", -80, 80),   # ±144°; it gets stuck beyond ~±170°
    "gripper":       ("y", "h", 0, 100),
}


def main(scr):
    curses.curs_set(0)
    scr.nodelay(True)

    cfg = SO101FollowerConfig(port=PORT, id=ROBOT_ID, calibration_dir=CALIB_DIR, use_degrees=False,
                              max_relative_target=15.0)
    robot = SO101Follower(cfg)
    robot.connect(calibrate=False)
    try:
        obs = robot.get_observation()
        target = {j: obs[f"{j}.pos"] for j in KEYS}
        step = STEP
        msg = ""
        while True:
            k = scr.getch()
            while k != -1:
                c = chr(k) if 0 <= k < 256 else ""
                if c == "x":
                    return
                if c == "+":
                    step = min(step * 2, 16)
                elif c == "-":
                    step = max(step / 2, 0.5)
                elif c == " ":  # re-sync with the real position
                    obs = robot.get_observation()
                    target = {j: obs[f"{j}.pos"] for j in KEYS}
                for j, (up, down, lo, hi) in KEYS.items():
                    if c == up:
                        target[j] = min(hi, target[j] + step)
                    elif c == down:
                        target[j] = max(lo, target[j] - step)
                k = scr.getch()

            robot.send_action({f"{j}.pos": v for j, v in target.items()})
            obs = robot.get_observation()

            scr.erase()
            scr.addstr(0, 0, "SO-101 keyboard   [x] quit   [+/-] step   [space] resync")
            scr.addstr(1, 0, f"step = {step}")
            scr.addstr(3, 0, f"{'joint':<15}{'keys':<9}{'target':>9}{'actual':>9}")
            for i, (j, (up, down, _, _)) in enumerate(KEYS.items()):
                scr.addstr(4 + i, 0, f"{j:<15}{up}/{down:<7}{target[j]:>9.1f}"
                                     f"{obs[f'{j}.pos']:>9.1f}")
            scr.addstr(11, 0, "WARNING: on exit torque turns off and the arm drops. Hold it.")
            scr.addstr(12, 0, msg)
            scr.refresh()
            time.sleep(0.02)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    curses.wrapper(main)
