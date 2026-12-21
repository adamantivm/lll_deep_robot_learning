"""Drive the SO-101 follower with a gamepad (PlayStation / Xbox / generic).

Usage:  python teleop_gamepad.py

  Left stick  X -> shoulder_pan      Right stick X -> wrist_flex
  Left stick  Y -> shoulder_lift     Right stick Y -> elbow_flex
  L1 / R1       -> wrist_roll        L2 / R2       -> close / open gripper
  △ (Y)         -> resync with the real position
  □ (X)         -> slow mode on/off
  Options/Start -> quit (WARNING: torque turns off, hold the arm)

If an axis moves the wrong way, flip its sign in INVERT.
"""
import os
import sys
import time

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from pathlib import Path

import pygame
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from pygame._sdl2 import controller as sdlc

PORT, ROBOT_ID = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00", "my_follower"
# Calibration versioned in the repo (in the devcontainer HF_HOME is a separate volume)
CALIB_DIR = Path(__file__).resolve().parents[3] / "setups/julian_desk/calibration/robots/so_follower"
SPEED = 70.0       # units/s at full deflection (full range = 200; gripper = 100)
SLOW = 0.3         # slow mode factor
DEADZONE = 0.12
HZ = 50

INVERT = {  # 1 or -1 to flip the direction of each joint
    "shoulder_pan": 1, "shoulder_lift": -1, "elbow_flex": -1,
    "wrist_flex": 1, "wrist_roll": 1, "gripper": 1,
}
LIMITS = {j: (-100.0, 100.0) for j in INVERT}
LIMITS["gripper"] = (0.0, 100.0)
# wrist_roll: it gets stuck beyond ~±170° (measured by sweeping it in 10° steps).
# ±80 = ±144° from the calibration pose.
LIMITS["wrist_roll"] = (-80.0, 80.0)


def stick(c, axis):
    v = c.get_axis(axis) / 32767.0
    if abs(v) < DEADZONE:
        return 0.0
    return (v - DEADZONE * (1 if v > 0 else -1)) / (1 - DEADZONE)


def trigger(c, axis):
    v = c.get_axis(axis) / 32767.0
    return v if v > 0.05 else 0.0


def main():
    pygame.init()
    sdlc.init()
    if sdlc.get_count() == 0 or not sdlc.is_controller(0):
        sys.exit("Gamepad not found.")
    pad = sdlc.Controller(0)
    print(f"Gamepad: {pad.name}")

    robot = SO101Follower(SO101FollowerConfig(
        port=PORT, id=ROBOT_ID, calibration_dir=CALIB_DIR, use_degrees=False, max_relative_target=15.0))
    robot.connect(calibrate=False)

    def resync():
        obs = robot.get_observation()
        return {j: obs[f"{j}.pos"] for j in INVERT}

    target = resync()
    slow = False
    prev = {}
    dt = 1.0 / HZ
    try:
        while True:
            pygame.event.pump()

            def pressed(btn):  # rising edge
                now = pad.get_button(btn)
                was = prev.get(btn, False)
                prev[btn] = now
                return now and not was

            if pressed(pygame.CONTROLLER_BUTTON_START):
                break
            if pressed(pygame.CONTROLLER_BUTTON_Y):
                target = resync()
            if pressed(pygame.CONTROLLER_BUTTON_X):
                slow = not slow

            rate = {
                "shoulder_pan":  stick(pad, pygame.CONTROLLER_AXIS_LEFTX),
                "shoulder_lift": stick(pad, pygame.CONTROLLER_AXIS_LEFTY),
                "elbow_flex":    stick(pad, pygame.CONTROLLER_AXIS_RIGHTY),
                "wrist_flex":    stick(pad, pygame.CONTROLLER_AXIS_RIGHTX),
                "wrist_roll":    float(pad.get_button(pygame.CONTROLLER_BUTTON_RIGHTSHOULDER))
                               - float(pad.get_button(pygame.CONTROLLER_BUTTON_LEFTSHOULDER)),
                "gripper":       trigger(pad, pygame.CONTROLLER_AXIS_TRIGGERRIGHT)
                               - trigger(pad, pygame.CONTROLLER_AXIS_TRIGGERLEFT),
            }
            k = SPEED * dt * (SLOW if slow else 1.0)
            for j, r in rate.items():
                lo, hi = LIMITS[j]
                target[j] = min(hi, max(lo, target[j] + INVERT[j] * r * k))

            robot.send_action({f"{j}.pos": v for j, v in target.items()})

            line = "  ".join(f"{j[:8]}={v:6.1f}" for j, v in target.items())
            print(f"\r{'slow' if slow else 'fast'} | {line}", end="", flush=True)
            time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nDisconnecting (torque off)...")
        robot.disconnect()


if __name__ == "__main__":
    main()
