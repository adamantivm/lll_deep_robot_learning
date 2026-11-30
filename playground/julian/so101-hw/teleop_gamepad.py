"""Control del SO-101 follower con un gamepad (PlayStation / Xbox / genérico).

Uso:  .venv/bin/python teleop_gamepad.py

  Stick izq  X  -> shoulder_pan      Stick der  X -> wrist_flex
  Stick izq  Y  -> shoulder_lift     Stick der  Y -> elbow_flex
  L1 / R1       -> wrist_roll        L2 / R2      -> cerrar / abrir gripper
  △ (Y)         -> resync con la posición real
  □ (X)         -> modo lento on/off
  Options/Start -> salir (OJO: se apaga el torque, sostené el brazo)

Si un eje se mueve al revés, cambiá el signo en INVERT.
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
# Calibración versionada en el repo (en el devcontainer HF_HOME es otro volumen)
CALIB_DIR = Path(__file__).parent / "calibration" / "robots" / "so_follower"
SPEED = 70.0       # unidades/seg a fondo (recorrido total = 200; gripper = 100)
SLOW = 0.3         # factor del modo lento
DEADZONE = 0.12
HZ = 50

INVERT = {  # 1 o -1 para dar vuelta el sentido de cada joint
    "shoulder_pan": 1, "shoulder_lift": -1, "elbow_flex": -1,
    "wrist_flex": 1, "wrist_roll": 1, "gripper": 1,
}
LIMITS = {j: (-100.0, 100.0) for j in INVERT}
LIMITS["gripper"] = (0.0, 100.0)
# wrist_roll: más allá de ~±170° se traba (medido con test_wrist_roll_seam.py).
# ±80 = ±144° desde la pose de calibración.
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
        sys.exit("No encuentro el gamepad.")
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

            def pressed(btn):  # flanco de subida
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
            print(f"\r{'LENTO ' if slow else 'rápido'} | {line}", end="", flush=True)
            time.sleep(dt)
    except KeyboardInterrupt:
        pass
    finally:
        print("\nDesconectando (torque off)...")
        robot.disconnect()


if __name__ == "__main__":
    main()
