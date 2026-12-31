# Run from biped_locomotion root, one unloaded servo connected at a time:
# python -E actuator_validation/read_servo_config.py
# python -E actuator_validation/configure_servo_m5.py
# After switching the power OFF then ON, verify configuration without writing:
# python -E actuator_validation/configure_servo_m5.py --verify-only
# IDs 5,10 (ankles): Kp=16. Other IDs 1..10: Kp=32. All: Kd=Ki=0.
# Spare IDs 11..14: explicitly specify --kp 16 or --kp 32.
"""Step 2: configure one STS3215 to match the existing Newton/BAM M5.

Checks firmware compatibility and torque OFF before writing. The *target*
gain and command-profile registers do NOT need to match before configuration.
Only mismatched intended registers are written, read back, and verified.
Never modifies ID, limits/protections, voltage, operating mode, velocity limit,
or acceleration multiplier. No motion commands or torque-enable commands.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import sleep

from read_servo_config import REGISTERS, derived_values, ROOT, DEFAULT_SDK

# Compatible firmware conditions, not gains that configuration is meant to change.
INVARIANTS = {
    "firmware_major": 3, "firmware_minor": 10, "mode": 0,
    "angle_resolution": 1, "speed_unit_coefficient": 50,
    "maximum_velocity": 68, "status": 0, "torque_enable": 0,
}
WRITABLE = {"eeprom_lock", "kp", "kd", "ki", "maximum_acceleration",
            "acceleration", "goal_speed"}
LIVE = {"goal_position", "present_position", "present_speed", "present_voltage",
        "temperature", "status", "moving", "present_current", "torque_enable"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",default="COM3")
    p.add_argument("--baudrate",type=int,default=1000000)
    p.add_argument("--sdk",type=Path,default=DEFAULT_SDK)
    p.add_argument("--kp",type=int,choices=(16,32),default=None,
                   help="Explicit gain for spare servo IDs 11..14 only")
    p.add_argument("--verify-only",action="store_true",
                   help="Verify readback without sending any write")
    args=p.parse_args()
    if not (args.sdk/"scservo_sdk").is_dir():
        raise FileNotFoundError(f"SDK folder not found: {args.sdk}")
    sys.path.insert(0,str(args.sdk))
    from scservo_sdk import PortHandler,sms_sts,COMM_SUCCESS

    port=PortHandler(args.port); packet=sms_sts(port)
    if not port.openPort(): raise RuntimeError(f"Cannot open {args.port}")
    try:
        if not port.setBaudRate(args.baudrate): raise RuntimeError("Cannot set baudrate")
        found=[]
        for sid in range(1,15):
            model,result,error=packet.ping(sid)
            if result==COMM_SUCCESS:
                found.append((sid,int(model),int(error)))
                print(f"ID {sid}: model={model}, status_error={error}")
        if len(found)!=1: raise RuntimeError(f"Connect exactly ONE servo. Found: {found}")
        sid,model,ping_error=found[0]
        if model!=777 or ping_error:
            raise RuntimeError(f"Unexpected model/status: {model}, {ping_error}")

        if sid<=10:
            kp=16 if sid in (5,10) else 32
            if args.kp is not None and args.kp!=kp:
                raise RuntimeError(f"ID {sid} requires Kp={kp} for current joint mapping.")
        else:
            if args.kp is None:
                raise RuntimeError("Spare ID 11..14: specify --kp 16 or --kp 32.")
            kp=args.kp
        target={"kp":kp,"kd":0,"ki":0,"maximum_acceleration":0,"acceleration":0,"goal_speed":0}

        def read_register(name):
            addr,size=REGISTERS[name]
            fn=packet.read1ByteTxRx if size==1 else packet.read2ByteTxRx
            for _ in range(3):
                value,result,error=fn(sid,addr)
                if result==COMM_SUCCESS and error==0:
                    return {"address":addr,"size":size,"raw":int(value),
                            "comm_result":int(result),"error":int(error)}
                sleep(.02)
            raise RuntimeError(f"Read {name} ({addr}) failed: comm={result}, error={error}")

        def read_all():
            return {name:read_register(name) for name in REGISTERS}

        def raw(regs,name): return regs[name]["raw"]

        def write_checked(name,value):
            if name not in WRITABLE: raise RuntimeError(f"Disallowed write: {name}")
            addr,size=REGISTERS[name]
            fn=packet.write1ByteTxRx if size==1 else packet.write2ByteTxRx
            result,error=fn(sid,addr,int(value))
            sleep(.10)
            if result!=COMM_SUCCESS or error:
                raise RuntimeError(f"Write {name} failed: comm={result}, error={error}")
            readback=raw({name:read_register(name)},name)
            if readback!=value:
                raise RuntimeError(f"Readback {name}: expected {value}, got {readback}")
            print(f"{name} [{addr}] = {readback} (verified)")

        before=read_all()
        old={n:raw(before,n) for n in REGISTERS}
        mismatch={n:(old[n],v) for n,v in INVARIANTS.items() if old[n]!=v}
        if old["id"]!=sid:mismatch["id"]=(old["id"],sid)
        if old["phase"]&0x0C!=0x0C:mismatch["phase"]=(old["phase"],"bits 2 and 3 set")
        if old["eeprom_lock"] not in (0,1):mismatch["eeprom_lock"]=(old["eeprom_lock"],"0 or 1")
        # Initial gain/profile mismatches are intentionally NOT in this guard.
        if mismatch:
            raise RuntimeError(f"Firmware/operating state incompatible; no writes: {mismatch}")

        print(f"ID {sid} | target Kp={kp}, Kd=0, Ki=0, rate-only profile")
        changes={n:(old[n],v) for n,v in target.items() if old[n]!=v}
        for n,v in target.items():
            print(f"{n:22s}: {old[n]} -> {v}" if n in changes else f"{n:22s}: {v} (already correct)")
        print(f"EEPROM lock: {old['eeprom_lock']}; torque: OFF")

        if not args.verify_only and (changes or old["eeprom_lock"]!=1):
            attempted=[]
            problem=None
            try:
                if old["eeprom_lock"]==1:
                    write_checked("eeprom_lock",0)
                # Write only actual differences; reg85 before reg41.
                for n,v in target.items():
                    if n not in changes:continue
                    attempted.append(n)  # write could have succeeded despite failed ACK
                    write_checked(n,v)
                for n,v in target.items():
                    if read_register(n)["raw"]!=v:
                        raise RuntimeError(f"Final register mismatch: {n}")
            except BaseException as e:
                problem=e
                print("Configuration interrupted/failed. Attempting to restore changed registers.")
                for n in reversed(attempted):
                    try:write_checked(n,old[n])
                    except Exception as restore_error:
                        print(f"RESTORE NOT VERIFIED {n}: {restore_error}")
            finally:
                # Always attempt to re-lock after any configuration transaction.
                try:write_checked("eeprom_lock",1)
                except Exception as lock_error:
                    print(f"EEPROM LOCK NOT VERIFIED: {lock_error}")
                    if problem is None:problem=lock_error
            if problem is not None:raise problem

        after=read_all() if not args.verify_only else before
        final={n:raw(after,n) for n in REGISTERS}
        expected={**INVARIANTS,**target,"id":sid,"eeprom_lock":1}
        wrong={n:(final[n],v) for n,v in expected.items() if final[n]!=v}
        if final["phase"]&0x0C!=0x0C:wrong["phase"]=(final["phase"],"bits 2 and 3 set")
        # Only the listed targets and EEPROM lock are allowed to change.
        protected=set(REGISTERS)-LIVE-set(target)-{"eeprom_lock"}
        unexpected={n:(old[n],final[n]) for n in protected if old[n]!=final[n]}
        derived=derived_values(after)
        matched=not wrong and not unexpected and derived["profile_enabled_bam_interpretation"] is False
        timestamp=datetime.now().strftime("%Y%m%d_%H%M%S")
        report={
            "timestamp":timestamp,"step":2,"port":args.port,"baudrate":args.baudrate,
            "servo_id":sid,"model_number":model,"ping_error":ping_error,
            "read_only":args.verify_only,"all_reads_ok":True,
            "profile_match":matched,"expected_targets":target,
            "requested_changes":changes,"mismatch":wrong,"unexpected_changes":unexpected,
            "registers":after,"derived":derived,
            "note":"M5 gains and rate-only command profile; no protection changes.",
        }
        out=ROOT/"data";out.mkdir(parents=True,exist_ok=True)
        suffix="verified" if args.verify_only else "configured"
        save=out/f"servo_{sid:02d}_m5_{suffix}_{timestamp}.json"
        save.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        print(f"Saved: {save}")
        if not matched:
            raise RuntimeError(f"FAIL: configuration readback mismatch: {wrong}; protected changes: {unexpected}")
        print(f"PASS ID {sid}: Kp={kp}, Kd=0, Ki=0, reg85=0, reg41=0, goal_speed=0, EEPROM locked.")
        if not args.verify_only:
            print("Next: power-cycle servo, then run the same script with --verify-only.")
    finally:
        port.closePort()


if __name__=="__main__":
    main()