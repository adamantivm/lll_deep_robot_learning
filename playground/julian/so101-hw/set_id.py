"""Cambia el ID de un motor Feetech, aunque haya otros encadenados.

Uso:  python set_id.py <nuevo_id> [--from <id_actual>]   (por defecto --from 1)
  1 shoulder_pan, 2 shoulder_lift, 3 elbow_flex, 4 wrist_flex, 5 wrist_roll, 6 gripper
  (7 = ID temporal para shoulder_pan mientras se encadena el resto)

Condiciones: ningún ID duplicado en el bus, el motor <id_actual> presente y <nuevo_id> libre.
La alternativa oficial es `lerobot-setup-motors`, pero pide cada motor solo en el bus.
"""
import argparse

import rustypot

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00"
NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex",
         4: "wrist_flex", 5: "wrist_roll", 6: "gripper", 7: "temporal"}
_, STS3215 = rustypot.find_model("sts3215")

ap = argparse.ArgumentParser()
ap.add_argument("new_id", type=int, choices=NAMES)
ap.add_argument("--from", dest="cur", type=int, default=1)
a = ap.parse_args()

with rustypot.Bus(PORT, 1_000_000, 0.05, {}) as bus:
    try:
        found = bus.broadcast_scan(STS3215)
    except (RuntimeError, OSError) as e:  # dos motores con el mismo ID responden a la vez y la respuesta llega rota
        raise SystemExit(f"ABORTO: error al escanear ({e}). ¿Dos motores con el mismo ID?")
    print(f"En el bus: {sorted(found)}")

    if a.cur == a.new_id:
        raise SystemExit(f"Ya tiene ID {a.new_id}. Nada que hacer.")
    if a.cur not in found:
        raise SystemExit(f"ABORTO: no hay ningún motor con ID {a.cur}")
    if a.new_id in found:
        raise SystemExit(f"ABORTO: el ID {a.new_id} ya está en uso")

    # rustypot apaga el torque y abre/cierra el lock de la EEPROM por nosotros
    bus.change_id(STS3215, a.cur, a.new_id)
    if a.new_id not in bus.scan(STS3215, [a.new_id]):
        raise SystemExit(f"ERROR: no responde en ID {a.new_id} después de escribir")

print(f"OK: ID {a.cur} -> {a.new_id} ({NAMES[a.new_id]})")
