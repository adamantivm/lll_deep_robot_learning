"""Lleva el SO-101 follower a la pose de calibración (todos los motores en 2047, el "medio" que fija
LeRobot al calibrar) con un movimiento suave, y lo deja SOSTENIDO con torque.

  python go_calibration_pose.py            # ir a la pose y quedarse con torque
  python go_calibration_pose.py --release  # apagar torque (¡sostener el brazo!)

Si algún motor pasa 70 % de carga durante el movimiento, se frena y sostiene donde está.

Usa el bus de LeRobot del SO-101 (`SerialMotorsBus`), pero no `robot.connect()`: ese reconfigura
los motores y prende el torque, y acá queremos prenderlo nosotros con goal = posición actual.
"""
import math
import sys
import time
from pathlib import Path

from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT, ROBOT_ID = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00", "my_follower"
CALIB_DIR = Path(__file__).parent / "calibration" / "robots" / "so_follower"
HOME = 2047
DEG = 4096 / 360
MAX_LOAD = 700  # 70 % (Present_Load va de -1000 a 1000)

bus = SO101Follower(SO101FollowerConfig(port=PORT, id=ROBOT_ID, calibration_dir=CALIB_DIR)).bus
bus.connect()  # el handshake verifica que estén los 6 motores con el modelo correcto


def pos():
    return bus.sync_read("Present_Position", normalize=False)


if "--release" in sys.argv:
    bus.disconnect()  # por defecto apaga el torque de todos
    print("Torque apagado en todos los motores.")
    sys.exit()

start = pos()
delta_deg = max(abs(HOME - p) for p in start.values()) / DEG
T = max(3.0, delta_deg / 30)  # ~30°/s el joint que más se mueve
print("Inicio (° desde la pose):", {m: round((p - HOME) / DEG) for m, p in start.items()})
print(f"Movimiento de {T:.1f} s")

bus.sync_write("Goal_Position", start, normalize=False)  # torque ON sin saltos
bus.enable_torque()

t0, aborted = time.time(), None
while (t := time.time() - t0) < T:
    s = 0.5 - 0.5 * math.cos(math.pi * t / T)  # rampa suave
    bus.sync_write("Goal_Position", {m: round(p + (HOME - p) * s) for m, p in start.items()},
                   normalize=False)
    if int(t * 50) % 10 == 0:
        loads = bus.sync_read("Present_Load")
        over = {m: ld for m, ld in loads.items() if abs(ld) > MAX_LOAD}
        if over:
            aborted = next(iter(over.items()))
            bus.sync_write("Goal_Position", pos(), normalize=False)
            print(f">>> FRENADO: {aborted[0]} con carga {aborted[1] / 10:.0f}%. Sostiene donde está.")
            break
    time.sleep(0.02)

if not aborted:
    bus.sync_write("Goal_Position", dict.fromkeys(start, HOME), normalize=False)
    time.sleep(1.0)

final, loads = pos(), bus.sync_read("Present_Load")
print(f"\n{'joint':<14}{'pos':>6}{'error':>8}{'≈grados':>9}{'carga':>8}")
for m, p in final.items():
    print(f"{m:<14}{p:>6}{HOME - p:>+8}{(HOME - p) / DEG:>+9.1f}{loads[m] / 10:>+7.1f}%")
print("\nTorque ENCENDIDO: el brazo queda sostenido en la pose.")
print("Para soltarlo (sosteniéndolo): python go_calibration_pose.py --release")
bus.disconnect(disable_torque=False)
