"""Step 3: record 20 no-load cases with the rate-only firmware profile.

Run in biped_locomotion:
    python -E actuator_validation/record_step.py

Trajectory formulas reproduce Rhoban/bam v1.2.0, bam/trajectory.py.
Copyright 2025 Marc Duclusaud & Grégoire Passault; Apache-2.0.
https://github.com/Rhoban/bam/blob/v1.2.0/bam/trajectory.py
No external BAM or MuJoCo dependency is required for data collection.
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from read_servo_config import DEFAULT_SDK

KPS = [32, 16]
BAM_NAMES = ["steps", "half_sine", "up_and_down", "sin_sin", "sin_time_square"]
AMPLITUDES = [10, 20, 30, 45, 60]
FREQUENCY = 0.5
CYCLES = 3
CMD_DT = 0.020
FB_DT = 0.005
REST = 5.0
RAD = 2 * math.pi / 4096

OUT = None
ID = None
original_kp = None
port = packet = None
COMM_SUCCESS = 0
VMIN = VMAX = TEMP_STOP = CENTER = None


def bam_target(name, t):
    """Same scalar trajectories as the BAM 1.2.0 source (6 s each)."""
    if name == "steps":
        stages = [(0,0), (1,.75), (2.5,1.55), (4,.75), (5,0), (6,0)]
        for (t0,q0), (t1,q1) in zip(stages, stages[1:]):
            if t0 <= t <= t1:
                return q0, True
        return (stages[0][1] if t < 0 else stages[-1][1]), True
    if name == "half_sine":
        return math.sin(t/2)*math.pi/2, True
    if name == "up_and_down":
        # Cubic Hermite with zero endpoint velocities (same keyframes).
        if t <= 0:
            return 0.0, True
        if t >= 6:
            return .8*math.pi/2, True
        q0, q1, x = (0,math.pi/2,t/3) if t <= 3 else (math.pi/2,.8*math.pi/2,(t-3)/3)
        return q0+(q1-q0)*(3*x*x-2*x*x*x), True
    if name == "sin_sin":
        return math.sin(t)*math.pi/2 + .5*math.sin(5*t)*math.sin(2*t), True
    if name == "sin_time_square":
        return math.sin(t*t), True
    raise ValueError(name)


def read2(addr):
    value, result, error = packet.read2ByteTxRx(ID, addr)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"Read error: {addr}")
    return value


def require_rate_only():
    # Register 41=0 alone does NOT disable the acceleration profile.
    a, am, mult = read(41), read(85), read(86)
    speed = read2(46)
    if (a, am, speed) != (0, 0, 0):
        raise RuntimeError(f"Step 2 profile mismatch: reg41={a}, reg85={am}, reg46={speed}. "
                           "Run configure_servo_m5.py and verify before recording.")
    if read(55) != 1:
        raise RuntimeError("EEPROM is not locked")
    return a, am, mult


def read(addr):
    value, result, error = packet.read1ByteTxRx(ID, addr)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"Read error: {addr}")
    return value


def write(addr, value):
    result, error = packet.write1ByteTxRx(ID, addr, value)
    if result != COMM_SUCCESS or error:
        raise RuntimeError(f"Write error: {addr}")


def move(goal, speed=0, acc=0):
    t_send = time.perf_counter()
    result, error = packet.WritePosEx(ID, int(goal), speed, acc)
    t_ack = time.perf_counter()
    if result != COMM_SUCCESS or error:
        raise RuntimeError("Motion command error")
    return t_send, t_ack


def feedback(with_timing=False):
    t1 = time.perf_counter()
    buf, result, error = packet.readTxRx(ID, 56, 10)
    t2 = time.perf_counter()
    if result != COMM_SUCCESS or error or len(buf) != 10:
        raise RuntimeError("Feedback error")
    pos = buf[0] | (buf[1] << 8)
    speed = packet.scs_tohost(buf[2] | (buf[3] << 8), 15)
    if not 0 <= pos <= 4095:
        raise RuntimeError(f"Invalid encoder position: {pos}")
    result = ((t1+t2)/2, pos, speed, buf[6]/10, buf[7], buf[9])
    return (*result, t1, t2) if with_timing else result


def check(v, temp, status):
    if status != 0:
        raise RuntimeError(f"Servo status={status}")
    if not VMIN <= v <= VMAX:
        confirmed = read(62)/10
        if not VMIN <= confirmed <= VMAX:
            raise RuntimeError(f"Confirmed voltage alarm: {confirmed} V")
    if temp >= TEMP_STOP:
        confirmed = read(63)
        if confirmed >= TEMP_STOP:
            raise RuntimeError(f"Confirmed high temperature: {confirmed} C")


def set_kp(kp):
    if read(21) != kp:
        write(40, 0)
        write(55, 0)
        try:
            write(21, kp)
        finally:
            write(55, 1)
    if read(21) != kp or read(55) != 1:
        raise RuntimeError("Kp or EEPROM verification failed")


def prepare_center():
    _, pos, _, v, temp, status = feedback()
    # check(v, temp, status)
    move(pos)
    write(40, 1)
    move(CENTER, speed=200, acc=10)

    # Kp=16 can settle a few encoder counts away from its target.
    # The M5 replay uses the measured initial position, not an assumed zero.
    tolerance = 12
    deadline = time.perf_counter() + abs(CENTER-pos)/200 + 5
    stable_count = 0
    while time.perf_counter() < deadline:
        _, pos, speed, v, temp, status = feedback()
        # check(v, temp, status)
        if abs(pos-CENTER) <= tolerance and abs(speed) <= 50:
            stable_count += 1
            if stable_count >= 3:
                break
        else:
            stable_count = 0
        time.sleep(.02)
    else:
        raise RuntimeError(
            f"Cannot reach test center: target={CENTER}, "
            f"actual={pos}, error={pos-CENTER} counts, speed={speed}, "
            f"voltage={v} V, temperature={temp} C"
        )

    # Restore the disabled profile and full configured velocity before sampling.
    move(CENTER, speed=0, acc=0)
    time.sleep(.5)
    _, pos, speed, v, temp, status = feedback()
    # check(v, temp, status)
    if abs(pos-CENTER) > tolerance or abs(speed) > 50:
        raise RuntimeError(
            f"Unstable test center: target={CENTER}, actual={pos}, "
            f"error={pos-CENTER} counts, speed={speed}"
        )
    require_rate_only()
    print(f"Initial position: {pos}, error={pos-CENTER} counts")


def trial_specs():
    for name in BAM_NAMES:
        def traj(t, n=name):
            return bam_target(n, t)
        yield dict(name=name, group="bam", duration=6.0,
                   func=traj, amplitude_deg=None, frequency_hz=None, steady_start_s=0.0)
    for amplitude in AMPLITUDES:
        def sine(t, a=amplitude):
            return math.radians(a)*math.sin(2*math.pi*FREQUENCY*t), True
        yield dict(name=f"sine_A{amplitude:02d}", group="amplitude",
                   duration=CYCLES/FREQUENCY, func=sine, amplitude_deg=amplitude,
                   frequency_hz=FREQUENCY, steady_start_s=1/FREQUENCY)


def run_case(spec, kp):
    name = spec["name"]
    duration = spec["duration"]
    prefix = f"servo_{ID:02d}_kp{kp}_{name}"
    rows, commands = [], []
    completed = False
    meta = None
    print(f"\n=== {name} | Kp={kp} ===")
    try:
        require_rate_only()
        prepare_center()
        a, am, mult = require_rate_only()
        meta = dict(
            servo_id=ID, trajectory=name, group=spec["group"],
            amplitude_deg=spec["amplitude_deg"], frequency_hz=spec["frequency_hz"],
            steady_start_s=spec["steady_start_s"], duration_s=duration,
            kp=read(21), kd=read(22), ki=read(23), mode=read(33),
            acceleration=a, maximum_acceleration=am,
            acceleration_multiplier=mult, maximum_velocity=read(84),
            firmware_profile="rate_only", angle_resolution=read(30),
            speed_unit_coefficient=read(82),
            trajectory_source="Rhoban/bam v1.2.0; analytic reproduction",
            center_count=CENTER, load="unloaded", bam_version="1.2.0",
            timing_method="host perf_counter; command arrival estimated as midpoint of send and ACK; feedback midpoint",
            command_dt_s=CMD_DT, feedback_dt_s=FB_DT
        )
        if (meta["kp"], meta["kd"], meta["ki"], meta["mode"]) != (kp,0,0,0):
            raise RuntimeError("Servo control configuration mismatch")

        start = time.perf_counter()
        cmd_due = fb_due = start
        goal = CENTER
        while time.perf_counter()-start < duration:
            now = time.perf_counter()
            if now >= cmd_due:
                q, enabled = spec["func"](now-start)
                if not enabled:
                    raise RuntimeError("Unexpected torque-off trajectory")
                goal = CENTER + round(q/RAD)
                if not 0 <= goal <= 4095:
                    raise RuntimeError("Goal outside encoder range")
                t_send, t_ack = move(goal)
                rtt = t_ack-t_send
                commands.append([t_send-start, goal, (goal-CENTER)*RAD,
                                 t_ack-start, rtt, rtt/2,
                                 (t_send+t_ack)/2-start])
                cmd_due += CMD_DT
                while cmd_due <= time.perf_counter():
                    cmd_due += CMD_DT
            if time.perf_counter() >= fb_due:
                t, pos, speed, v, temp, status, t_read_start, t_read_end = feedback(with_timing=True)
                rows.append([t-start, goal, pos, (goal-CENTER)*RAD,
                             (pos-CENTER)*RAD, speed, v, temp, status,
                             t_read_start-start, t_read_end-start,
                             t_read_end-t_read_start])
                # check(v, temp, status)
                fb_due += FB_DT
                while fb_due <= time.perf_counter():
                    fb_due += FB_DT
            time.sleep(.0005)
        require_rate_only()
        if len(commands) < 2 or len(rows) < 2:
            raise RuntimeError("Insufficient data")
        completed = True
        print(f"Completed: {len(commands)} commands, {len(rows)} samples")
        if len(commands) != round(duration/CMD_DT) or len(rows) != round(duration/FB_DT):
            print("NOTE: actual sample counts differ from nominal; retain actual timestamps.")
        mean_delay_ms = sum(x[5] for x in commands)/len(commands)*1000
        print(f"Mean estimated command delay: {mean_delay_ms:.3f} ms")
    finally:
        packet.write1ByteTxRx(ID, 40, 0)
        if rows and meta is not None:
            with (OUT/f"{prefix}_feedback.csv").open("w", newline="") as f:
                w=csv.writer(f)
                w.writerow(["t_s","goal_count","pos_count","q_ref_rad","q_rad",
                            "speed_raw","voltage_V","temperature_C","status",
                            "t_read_start_s","t_read_end_s","read_rtt_s"])
                w.writerows(rows)
            with (OUT/f"{prefix}_commands.csv").open("w", newline="") as f:
                w=csv.writer(f)
                w.writerow(["t_s","goal_count","q_ref_rad","t_ack_s","command_rtt_s",
                            "estimated_delay_s","t_arrival_est_s"])
                w.writerows(commands)
            meta["completed"] = completed
            meta["command_samples"] = len(commands)
            meta["feedback_samples"] = len(rows)
            (OUT/f"{prefix}_config.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


def main():
    global port, packet, ID, original_kp, OUT, VMIN, VMAX, TEMP_STOP, CENTER, COMM_SUCCESS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--baudrate", type=int, default=1000000)
    parser.add_argument("--sdk", type=Path, default=DEFAULT_SDK)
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
            raise RuntimeError("Baudrate error")
        found = []
        for id in range(1,15):
            model,result,error=packet.ping(id)
            if result==COMM_SUCCESS:
                found.append((id,model,error))
                print(f"Found ID={id}, model={model}, error={error}")
        if len(found)!=1:
            raise RuntimeError("Connect exactly one unloaded servo")
        ID, model, error=found[0]
        if model!=777 or error:
            raise RuntimeError("Servo not ready")
        if (read(22),read(23),read(33),read(40))!=(0,0,0,0):
            raise RuntimeError("Match servo configuration and disable torque first")

        if (read(0),read(1),read(30),read(82),read(84))!=(3,10,1,50,68) or (read(18)&12)!=12:
            raise RuntimeError("Firmware/velocity configuration does not match Step 1")
        require_rate_only()
        original_kp=read(21)
        if original_kp not in (16,32):
            raise RuntimeError("Expected original Kp=16 or 32")
        OUT = ROOT / "data" / datetime.now().strftime("bam_suite_%Y%m%d_%H%M%S")
        OUT.mkdir(parents=True, exist_ok=False)
        VMIN=max(6.0,read(15)/10)
        VMAX=read(14)/10
        TEMP_STOP=read(13)-5
        margin=math.ceil((math.pi/2+.5)/RAD)+30
        _,pos,_,v,temp,status=feedback()
        # check(v,temp,status)
        CENTER=min(max(pos,margin),4095-margin)
        print(f"Test center: {CENTER}; temporary Kps: {KPS}; voltage limits: {VMIN}-{VMAX} V")
        for kp in KPS:
            set_kp(kp)
            require_rate_only()
            for spec in trial_specs():
                run_case(spec,kp)
                time.sleep(REST)
        print("\nALL 20 CASES COMPLETED")

    except KeyboardInterrupt:
        print("Stopped by user")
    finally:
        if ID is not None:
            packet.write1ByteTxRx(ID,40,0)
            if original_kp is not None:
                try:
                    # If centering was interrupted, restore goal speed/acceleration
                    # without commanding movement, then restore the position gain.
                    if read(41) != 0:
                        write(41, 0)
                    if read2(46) != 0:
                        result,error = packet.write2ByteTxRx(ID,46,0)
                        if result != COMM_SUCCESS or error or read2(46) != 0:
                            raise RuntimeError("Could not restore goal speed")
                    set_kp(original_kp)
                    require_rate_only()
                    print(f"Restored Kp={original_kp}; profile still rate-only")
                except Exception as exc:
                    print("Check Kp manually:",exc)
        port.closePort()
        if OUT is not None:
            print("Results:", OUT)

if __name__ == "__main__":
    main()