"""Step 2: match one STS3215 to the rate-only Newton/BAM M5 baseline.

Run from biped_locomotion (one unloaded servo attached):
    python -E actuator_validation/configure_servo_m5.py
After a power cycle, verify without writing:
    python -E actuator_validation/configure_servo_m5.py --verify-only

Reuses the read-only register map from Step 1. Unlock (55=0), write
85=0 then 41=0, and relock (55=1). Never changes voltage, current,
thermal, torque, position limits, velocity or acceleration multiplier.
Persistence was verified on firmware 3.10, servo ID 9; verify each servo.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import sleep

from read_servo_config import REGISTERS, derived_values, ROOT, DEFAULT_SDK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baudrate", type=int, default=1000000)
    parser.add_argument("--sdk", type=Path, default=DEFAULT_SDK)
    parser.add_argument("--verify-only", action="store_true",
                        help="Read and verify only; useful after a power cycle.")
    args = parser.parse_args()
    if not (args.sdk / "scservo_sdk").is_dir():
        raise FileNotFoundError(f"SDK folder not found: {args.sdk}")
    sys.path.insert(0, str(args.sdk))
    from scservo_sdk import PortHandler, sms_sts, COMM_SUCCESS

    port = PortHandler(args.port)
    packet = sms_sts(port)
    if not port.openPort():
        raise RuntimeError(f"Cannot open {args.port}")

    try:
        if not port.setBaudRate(args.baudrate):
            raise RuntimeError("Cannot set baudrate")

        found = []
        for sid in range(1, 15):
            model, result, error = packet.ping(sid)
            if result == COMM_SUCCESS:
                found.append((sid, model, error))
                print(f"ID {sid}: model={model}, status_error={error}")
        if len(found) != 1:
            raise RuntimeError(f"Connect exactly one servo. Found: {found}")
        sid, model, ping_error = found[0]
        if model != 777 or ping_error:
            raise RuntimeError(f"Unexpected model/status: {model}, {ping_error}")

        def read_register(name):
            addr, size = REGISTERS[name]
            fn = packet.read1ByteTxRx if size == 1 else packet.read2ByteTxRx
            for _ in range(3):
                value, result, error = fn(sid, addr)
                if result == COMM_SUCCESS and error == 0:
                    return {"address": addr, "size": size,
                            "raw": int(value), "comm_result": int(result),
                            "error": int(error)}
                sleep(0.02)
            raise RuntimeError(f"Read {name} ({addr}) failed: comm={result}, error={error}")

        def read_all():
            return {name: read_register(name) for name in REGISTERS}

        def get(regs, name):
            return regs[name]["raw"]

        def write_checked(name, value):
            addr, size = REGISTERS[name]
            if name not in ("eeprom_lock", "maximum_acceleration", "acceleration") or size != 1:
                raise RuntimeError("Unexpected write address")
            result, error = packet.write1ByteTxRx(sid, addr, value)
            sleep(0.10)
            if result != COMM_SUCCESS or error:
                raise RuntimeError(f"Write {name} failed: comm={result}, error={error}")
            actual = read_register(name)["raw"]
            if actual != value:
                raise RuntimeError(f"Readback {name}: requested {value}, got {actual}")
            print(f"{name} [{addr}]: {actual} (verified)")

        before = read_all()  # internal guard only; no before JSON is saved
        old = {name: get(before, name) for name in before}
        expected = {"firmware_major": 3, "firmware_minor": 10,
                    "mode": 0, "angle_resolution": 1, "kd": 0, "ki": 0,
                    "speed_unit_coefficient": 50, "maximum_velocity": 68,
                    "goal_speed": 0, "status": 0, "eeprom_lock": 1}
        mismatch = {name: (old[name], wanted) for name, wanted in expected.items()
                    if old[name] != wanted}
        if old["kp"] not in (16, 32):
            mismatch["kp"] = (old["kp"], "16 or 32")
        if old["phase"] & 0x0C != 0x0C:
            mismatch["phase"] = (old["phase"], "bits 2 and 3 set")
        if not args.verify_only and old["torque_enable"] != 0:
            mismatch["torque_enable"] = (old["torque_enable"], 0)
        if mismatch:
            raise RuntimeError(f"Servo does not match Step 1/M5 condition: {mismatch}")

        print(f"Current ID {sid}: reg41={old['acceleration']}, "
              f"reg85={old['maximum_acceleration']}, reg86={old['acceleration_multiplier']}")
        print("Kp =", old["kp"], "| Goal speed =", old["goal_speed"])

        if not args.verify_only:
            # Verified on firmware 3.10, ID 9:
            # unlock -> 85=0 -> 41=0 -> relock.
            modified = False
            try:
                write_checked("eeprom_lock", 0)
                modified = True
                write_checked("maximum_acceleration", 0)
                write_checked("acceleration", 0)
                if read_register("maximum_acceleration")["raw"] != 0:
                    raise RuntimeError("Maximum acceleration did not read back as zero.")
                if read_register("acceleration")["raw"] != 0:
                    raise RuntimeError("Acceleration did not read back as zero.")
            except Exception:
                if modified:
                    print("Configuration failed; restoring the original profile.")
                    try:
                        write_checked("maximum_acceleration", old["maximum_acceleration"])
                        write_checked("acceleration", old["acceleration"])
                        print("Original profile restored and verified.")
                    except Exception as restore_error:
                        print(f"RESTORE NOT VERIFIED: {restore_error}")
                raise
            finally:
                # Relock even if unlocking or a later write reports failure.
                write_checked("eeprom_lock", 1)

            after = read_all()
            live = {"torque_enable", "goal_position", "present_position",
                    "present_speed", "present_voltage", "temperature",
                    "status", "moving", "present_current"}
            protected = set(REGISTERS) - live - {"acceleration", "maximum_acceleration"}
            changed_unexpected = {name: (old[name], get(after, name))
                                  for name in protected
                                  if old[name] != get(after, name)}
            if changed_unexpected:
                raise RuntimeError(f"Unexpected changes: {changed_unexpected}")
            if get(after, "torque_enable") != 0 or get(after, "status") != 0:
                raise RuntimeError("Servo torque/status changed unexpectedly.")
            if get(after, "maximum_acceleration") != 0 or get(after, "acceleration") != 0:
                raise RuntimeError("Acceleration settings did not read back as zero.")
        else:
            after = before

        derived = derived_values(after)
        matched = (get(after, "acceleration") == 0
                   and get(after, "maximum_acceleration") == 0
                   and get(after, "eeprom_lock") == 1
                   and derived["profile_enabled_bam_interpretation"] is False)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {
            "timestamp": timestamp,
            "step": 2,
            "port": args.port,
            "baudrate": args.baudrate,
            "servo_id": sid,
            "model_number": model,
            "ping_error": ping_error,
            "read_only": args.verify_only,
            "all_reads_ok": True,
            "profile_match": matched,
            "registers": after,
            "derived": derived,
            "note": "Acceleration profile disabled; EEPROM locked; velocity limit preserved."
                    if matched else "Acceleration profile is not disabled.",
        }
        out = ROOT / "data"
        out.mkdir(parents=True, exist_ok=True)
        suffix = "verified" if args.verify_only else "configured"
        save = out / f"servo_{sid:02d}_m5_{suffix}_{timestamp}.json"
        save.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(derived, indent=2))
        print(f"Saved: {save}")
        if not matched:
            raise SystemExit("FAIL: profile not disabled. Recheck after power cycle or run configuration again.")
        print("PASS: M5 rate-only profile register configuration")
        if not args.verify_only:
            print("Next: power-cycle servo, then run the same script with --verify-only.")

    finally:
        port.closePort()


if __name__ == "__main__":
    main()