"""Step 1: read-only inventory of one STS3215 servo.
Run from biped_locomotion:
    python -E actuator_validation/read_servo_config.py
No write, torque-enable, or motion commands are sent.
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from time import sleep

ROOT = Path(__file__).resolve().parent
DEFAULT_SDK = ROOT.parents[1] / "STServo_Python" / "stservo-env"
RAD = 2.0 * math.pi / 4096.0

# FEETECH STS memory table, addresses in decimal, sizes in bytes.
# https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/
REGISTERS = {
    "firmware_major": (0, 1), "firmware_minor": (1, 1),
    "id": (5, 1), "baudrate_code": (6, 1),
    "min_angle": (9, 2), "max_angle": (11, 2),
    "max_temperature": (13, 1), "max_voltage": (14, 1),
    "min_voltage": (15, 1), "max_torque": (16, 2),
    "phase": (18, 1), "protection_flags": (19, 1),
    "kp": (21, 1), "kd": (22, 1), "ki": (23, 1),
    "deadzone_positive": (26, 1), "deadzone_negative": (27, 1),
    "protection_current": (28, 2), "angle_resolution": (30, 1),
    "position_offset": (31, 2), "mode": (33, 1),
    "holding_torque": (34, 1), "overload_time": (35, 1),
    "overload_torque": (36, 1), "overcurrent_time": (38, 1),
    "torque_enable": (40, 1), "acceleration": (41, 1),
    "goal_position": (42, 2), "goal_speed": (46, 2),
    "torque_limit": (48, 2), "eeprom_lock": (55, 1),
    "present_position": (56, 2), "present_speed": (58, 2),
    "present_voltage": (62, 1), "temperature": (63, 1),
    "status": (65, 1), "moving": (66, 1),
    "present_current": (69, 2),
    "moving_speed_threshold": (80, 1), "firmware_dt_ms": (81, 1),
    "speed_unit_coefficient": (82, 1), "minimum_velocity": (83, 1),
    "maximum_velocity": (84, 1), "maximum_acceleration": (85, 1),
    "acceleration_multiplier": (86, 1),
}


def derived_values(regs):
    def get(name):
        r = regs[name]
        return r["raw"] if r["comm_result"] == 0 and r["error"] == 0 else None

    a, am, mult = (get(k) for k in ("acceleration", "maximum_acceleration",
                                     "acceleration_multiplier"))
    res = get("angle_resolution")
    profile_acc = None
    if res == 1 and all(x is not None for x in (a, am, mult)):
        # BAM v1.2.0 register_acceleration(): firmware command profile only.
        # No inference that factory register 85 or 86 is writable.
        units = am * mult if a == 0 else min(a, am) if am > 0 else a
        profile_acc = float(units * 100.0 * RAD)
    v = get("maximum_velocity")
    factor = get("speed_unit_coefficient")
    vmax_est = (float(v * factor * RAD)
                if res == 1 and v is not None and factor is not None else None)
    phase = get("phase")
    major, minor = get("firmware_major"), get("firmware_minor")
    return {
        "firmware_version": f"{major}.{minor}" if major is not None and minor is not None else None,
        "profile_acceleration_rad_s2": profile_acc,
        "profile_acceleration_deg_s2": math.degrees(profile_acc) if profile_acc is not None else None,
        "profile_enabled_bam_interpretation": profile_acc > 0 if profile_acc is not None else None,
        "estimated_firmware_max_velocity_rad_s": vmax_est,
        "max_velocity_conversion": "reg84 * reg82 * 2*pi/4096 (estimated, not measured)",
        "bam_m5_identified_max_velocity_rad_s": 5.1109355980623965,
        "speed_command_fine_unit": bool(phase & 4) if phase is not None else None,
        "zero_speed_means_max_speed": bool(phase & 8) if phase is not None else None,
        "present_voltage_V": get("present_voltage") / 10 if get("present_voltage") is not None else None,
        "max_voltage_V": get("max_voltage") / 10 if get("max_voltage") is not None else None,
        "min_voltage_V": get("min_voltage") / 10 if get("min_voltage") is not None else None,
        "temperature_C": get("temperature"),
        "status": get("status"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baudrate", type=int, default=1000000)
    parser.add_argument("--sdk", type=Path, default=DEFAULT_SDK,
                        help="Folder containing scservo_sdk/")
    args = parser.parse_args()
    if not (args.sdk / "scservo_sdk").is_dir():
        raise FileNotFoundError(f"SCServo SDK folder not found: {args.sdk}. Set --sdk to its parent.")
    sys.path.insert(0, str(args.sdk))
    try:
        from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS
    except ModuleNotFoundError as exc:
        if exc.name == "serial":
            raise RuntimeError("Missing pyserial. Install it in this env: python -m pip install pyserial") from exc
        raise

    port = PortHandler(args.port)
    packet = sms_sts(port)
    if not port.openPort():
        raise RuntimeError(f"Cannot open {args.port}")
    try:
        if not port.setBaudRate(args.baudrate):
            raise RuntimeError(f"Cannot set baudrate {args.baudrate}")
        print(f"READ ONLY | {args.port} at {args.baudrate} bps")
        found = []
        for sid in range(1, 15):
            model, result, error = packet.ping(sid)
            if result == COMM_SUCCESS:
                found.append((sid, model, error))
                print(f"Found ID {sid:02d}: model={model}, status_error={error}")
        if not found:
            raise RuntimeError("No servo responding on IDs 1..14")
        if len(found) != 1:
            raise RuntimeError(f"Expected one connected servo, found {[x[0] for x in found]}. Disconnect the others.")
        sid, model, ping_error = found[0]
        regs = {}
        for name, (addr, size) in REGISTERS.items():
            read = packet.read1ByteTxRx if size == 1 else packet.read2ByteTxRx
            for attempt in range(3):
                value, result, error = read(sid, addr)
                if result == COMM_SUCCESS:
                    break
                sleep(.02)
            entry = {
                "address": addr, "size": size,
                "raw": int(value) if result == COMM_SUCCESS else None,
                "comm_result": int(result), "error": int(error),
            }
            regs[name] = entry
            print(f"{name:29s} [{addr:02d}] = {str(entry['raw']):>6s}  "
                  f"(comm={result}, error={error})")
        derived = derived_values(regs)
        all_ok = (ping_error == 0 and model == 777 and
                  all(r["comm_result"] == COMM_SUCCESS and r["error"] == 0
                      for r in regs.values()))
        report = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "port": args.port, "baudrate": args.baudrate,
            "servo_id": sid, "model_number": int(model),
            "ping_error": int(ping_error), "read_only": True,
            "all_reads_ok": all_ok, "registers": regs,
            "derived": derived,
        }
        out = ROOT / "data"
        out.mkdir(parents=True, exist_ok=True)
        save = out / f"servo_{sid:02d}_config_{report['timestamp']}.json"
        save.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\nDERIVED:")
        print(json.dumps(derived, indent=2))
        print(f"\nSaved: {save}")
        print("PASS: read-only inventory" if all_ok else "WARNING: review communication/status errors before proceeding")
        if regs["torque_enable"]["raw"] != 0:
            print("NOTE: servo torque is enabled; this script has not changed it.")
    finally:
        port.closePort()


if __name__ == "__main__":
    main()