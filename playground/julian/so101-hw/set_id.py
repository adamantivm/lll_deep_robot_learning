"""Change the ID of a Feetech motor, even with other motors daisy-chained.

Usage:  python set_id.py <new_id> [--from <current_id>]   (default --from 1)
  1 shoulder_pan, 2 shoulder_lift, 3 elbow_flex, 4 wrist_flex, 5 wrist_roll, 6 gripper
  (7 = temporary ID for shoulder_pan while the rest of the chain is set up)

Requirements: no duplicate IDs on the bus, motor <current_id> present and <new_id> free.
The official alternative is `lerobot-setup-motors`, but it needs each motor alone on the bus.
"""
import argparse

import rustypot

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00"
NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex",
         4: "wrist_flex", 5: "wrist_roll", 6: "gripper", 7: "temporary"}
_, STS3215 = rustypot.find_model("sts3215")

ap = argparse.ArgumentParser()
ap.add_argument("new_id", type=int, choices=NAMES)
ap.add_argument("--from", dest="cur", type=int, default=1)
a = ap.parse_args()

with rustypot.Bus(PORT, 1_000_000, 0.05, {}) as bus:
    try:
        found = bus.broadcast_scan(STS3215)
    except (RuntimeError, OSError) as e:
        # Two motors with the same ID answer at once and the reply arrives corrupted
        raise SystemExit(f"ABORT: scan failed ({e}). Two motors with the same ID?")
    print(f"On the bus: {sorted(found)}")

    if a.cur == a.new_id:
        raise SystemExit(f"Already has ID {a.new_id}. Nothing to do.")
    if a.cur not in found:
        raise SystemExit(f"ABORT: no motor with ID {a.cur}")
    if a.new_id in found:
        raise SystemExit(f"ABORT: ID {a.new_id} is already in use")

    # rustypot turns torque off and opens/closes the EEPROM lock for us
    bus.change_id(STS3215, a.cur, a.new_id)
    if a.new_id not in bus.scan(STS3215, [a.new_id]):
        raise SystemExit(f"ERROR: no answer at ID {a.new_id} after writing it")

print(f"OK: ID {a.cur} -> {a.new_id} ({NAMES[a.new_id]})")
