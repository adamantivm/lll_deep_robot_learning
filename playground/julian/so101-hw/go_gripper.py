"""Move ONLY the gripper to a value on LeRobot's 0..100 scale (0 = closed, 100 = open), using the
range in the calibration JSON. Made for tuning range_max by hand: edit the JSON, run, look, repeat.

  python go_gripper.py 100   # fully open, as the JSON defines it
  python go_gripper.py 0     # closed

The calibration lives in setups/julian_desk/calibration/ (see setups/README.md).

The JSON is read on every run, so edits apply right away. The conversion is done here, in the open:
  raw = range_min + value / 100 * (range_max - range_min)
At the end the gripper's torque is turned OFF, so it doesn't keep pushing against a stop.
"""
import json
import sys
import time
from pathlib import Path

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT, ROBOT_ID = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00", "my_follower"
CALIB_DIR = Path(__file__).resolve().parents[3] / "setups/julian_desk/calibration/robots/so_follower"
DEG = 4096 / 360  # servo ticks per degree

value = float(sys.argv[1])
cal = json.loads((CALIB_DIR / f"{ROBOT_ID}.json").read_text())["gripper"]
lo, hi = cal["range_min"], cal["range_max"]
target = round(lo + value / 100 * (hi - lo))
print(f"range {lo}..{hi} ({(hi - lo) / DEG:.0f}° of travel); {value:g} -> raw {target}")

bus = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID, calibration_dir=CALIB_DIR)).bus
bus.connect()  # only the handshake; robot.connect() would also rewrite the motors' settings

start = bus.read("Present_Position", "gripper", normalize=False)
bus.write("Goal_Position", "gripper", start, normalize=False)  # torque on without a jump
bus.enable_torque("gripper")
for i in range(1, 51):  # 1 s linear ramp from where it is to the target
    bus.write("Goal_Position", "gripper", round(start + (target - start) * i / 50), normalize=False)
    time.sleep(0.02)
time.sleep(0.5)

now = bus.read("Present_Position", "gripper", normalize=False)
load = bus.read("Present_Load", "gripper")
print(f"reached raw {now} (asked {target}), load {load / 10:+.0f}%")
bus.disable_torque("gripper")
bus.disconnect(disable_torque=False)
