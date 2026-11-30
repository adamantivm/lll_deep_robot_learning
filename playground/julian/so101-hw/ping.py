"""List the Feetech STS3215 motors on the bus with their ID, position, voltage and temperature.
Read-only.

Usage:  python ping.py

Uses rustypot (the driver behind LeRobot >= 0.7) directly, so it sees any ID,
not only the ones the SO-101 configuration expects.
"""
import rustypot

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00"
_, STS3215 = rustypot.find_model("sts3215")

with rustypot.Bus(PORT, 1_000_000, 0.05, {}) as bus:
    found = bus.broadcast_scan(STS3215)  # {id: model number}

if not found:
    raise SystemExit("No motor answered (12 V power on? bus cable plugged in?)")

# To read registers, the bus needs the definition of each ID
with rustypot.Bus(PORT, 1_000_000, 0.05, {i: STS3215 for i in found}) as bus:
    for i, model in sorted(found.items()):
        pos = bus.read_register(i, "present_position")
        volt = bus.read_register(i, "present_voltage") / 10
        temp = bus.read_register(i, "present_temperature")
        print(f"ID {i}: model={model} pos={pos} voltage={volt:.1f}V temp={temp}C")
