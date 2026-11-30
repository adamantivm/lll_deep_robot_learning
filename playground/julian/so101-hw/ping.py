"""Lista los motores Feetech STS3215 del bus con su ID, posición, voltaje y temperatura. Solo lee.

Uso:  python ping.py

Usa rustypot (el driver que usa LeRobot >= 0.7) directamente, así ve cualquier ID,
no solo los que espera la configuración del SO-101.
"""
import rustypot

PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C93149907-if00"
_, STS3215 = rustypot.find_model("sts3215")

with rustypot.Bus(PORT, 1_000_000, 0.05, {}) as bus:
    found = bus.broadcast_scan(STS3215)  # {id: número de modelo}

if not found:
    raise SystemExit("No respondió ningún motor (¿alimentación de 12 V? ¿cable del bus?)")

# Para leer registros, el bus tiene que conocer la definición de cada ID
with rustypot.Bus(PORT, 1_000_000, 0.05, {i: STS3215 for i in found}) as bus:
    for i, model in sorted(found.items()):
        pos = bus.read_register(i, "present_position")
        volt = bus.read_register(i, "present_voltage") / 10
        temp = bus.read_register(i, "present_temperature")
        print(f"ID {i}: model={model} pos={pos} voltage={volt:.1f}V temp={temp}C")
