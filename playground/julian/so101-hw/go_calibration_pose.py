"""Move the SO-101 follower to the calibration pose (every motor at 2047, the "middle" LeRobot sets
during calibration) with a smooth motion, and leave it HOLDING with torque on.

  python go_calibration_pose.py            # go to the pose and keep torque on
  python go_calibration_pose.py --release  # turn torque off (hold the arm!)

If any motor goes above 70 % load during the motion, it stops and holds where it is.

Uses LeRobot's SO-101 bus (`SerialMotorsBus`), but not `robot.connect()`: that reconfigures the
motors and turns torque on, and here we want to turn it on ourselves with goal = present position.
"""
import math
import sys
import time
from pathlib import Path

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT, ROBOT_ID = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00", "my_follower"
CALIB_DIR = Path(__file__).resolve().parents[3] / "setups/julian_desk/calibration/robots/so_follower"
HOME = 2047
DEG = 4096 / 360
MAX_LOAD = 700  # 70 % (Present_Load goes from -1000 to 1000)

bus = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID, calibration_dir=CALIB_DIR)).bus
bus.connect()  # the handshake checks that all 6 motors are there with the right model


def pos():
    return bus.sync_read("Present_Position", normalize=False)


if "--release" in sys.argv:
    bus.disconnect()  # turns torque off on every motor by default
    print("Torque off on all motors.")
    sys.exit()

start = pos()
delta_deg = max(abs(HOME - p) for p in start.values()) / DEG
T = max(3.0, delta_deg / 30)  # ~30°/s for the joint that moves the most
print("Start (° from the pose):", {m: round((p - HOME) / DEG) for m, p in start.items()})
print(f"Motion takes {T:.1f} s")

bus.sync_write("Goal_Position", start, normalize=False)  # torque ON without jumping
bus.enable_torque()

t0, aborted = time.time(), None
while (t := time.time() - t0) < T:
    s = 0.5 - 0.5 * math.cos(math.pi * t / T)  # smooth ramp
    bus.sync_write("Goal_Position", {m: round(p + (HOME - p) * s) for m, p in start.items()},
                   normalize=False)
    if int(t * 50) % 10 == 0:
        loads = bus.sync_read("Present_Load")
        over = {m: ld for m, ld in loads.items() if abs(ld) > MAX_LOAD}
        if over:
            aborted = next(iter(over.items()))
            bus.sync_write("Goal_Position", pos(), normalize=False)
            print(f">>> STOPPED: {aborted[0]} at {aborted[1] / 10:.0f}% load. Holding where it is.")
            break
    time.sleep(0.02)

if not aborted:
    bus.sync_write("Goal_Position", dict.fromkeys(start, HOME), normalize=False)
    time.sleep(1.0)

final, loads = pos(), bus.sync_read("Present_Load")
print(f"\n{'joint':<14}{'pos':>6}{'error':>8}{'≈deg':>9}{'load':>8}")
for m, p in final.items():
    print(f"{m:<14}{p:>6}{HOME - p:>+8}{(HOME - p) / DEG:>+9.1f}{loads[m] / 10:>+7.1f}%")
print("\nTorque ON: the arm stays held in the pose.")
print("To release it (hold it first): python go_calibration_pose.py --release")
bus.disconnect(disable_torque=False)
