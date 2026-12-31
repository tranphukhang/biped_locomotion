# RUN FROM biped_locomotion ROOT (conda activate biped_locomotion):
# Preview latest complete 6-gait simulation dataset (no serial access):
# python -E actuator_validation/replay_gait_servo.py
# Execute only after securing one unloaded servo ID 9 and checking travel:
# python -E actuator_validation/replay_gait_servo.py --execute
# Preview or run a single gait: --gait forward (add --execute only when ready)
# Different joint / servo: --joint R_knee --id 4 --direction -1
# Explicit older dataset: --dataset actuator_validation/data/gait_sim_newton_50hz_YYYYMMDD_HHMMSS
# Default result folder: gait_replay_servo_ID09_L_knee_YYYYMMDD_HHMMSS
"""Replay existing Newton 50 Hz QP-IK trajectories on ONE unloaded STS3215.

Default is a dry run with no serial access. Add --execute for motion.
Never changes EEPROM, gains, voltage/current/thermal/position limits.
Based on actuator_validation/read_servo_config.py, record_step.py and
FEETECH STS memory table: https://ftservo.github.io/ftservo-wiki/reference/parameter/memory-sts/
"""
import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_SDK = ROOT.parents[1] / "STServo_Python" / "stservo-env"
GAITS = ("forward", "backward", "side-left", "side-right", "yaw-left", "yaw-right")
DT = 0.020
RAD = 2 * math.pi / 4096
MARGIN = 32  # encoder counts; do not wrap or clip


def load_case(path, joint):
    with np.load(path, allow_pickle=False) as d:
        required = {"time_s", "joint_names", "q_ref_rad", "q_sim_rad",
                    "expected_kp", "control_hz", "reason", "sim_voltage_v"}
        if required - set(d.files):
            raise ValueError(f"{path}: missing {sorted(required-set(d.files))}")
        names = [str(x) for x in d["joint_names"].tolist()]
        if len(names) != 10 or len(set(names)) != 10 or joint not in names:
            raise ValueError(f"{path}: invalid/unknown joint names {names}")
        t = np.asarray(d["time_s"], dtype=float)
        ref = np.asarray(d["q_ref_rad"], dtype=float)
        sim = np.asarray(d["q_sim_rad"], dtype=float)
        kp = np.asarray(d["expected_kp"], dtype=float)
        hz = float(d["control_hz"].item())
        vin = float(d["sim_voltage_v"].item())
        reason = str(d["reason"].item())
        gait = str(d["gait"].item()) if "gait" in d else path.stem
        if gait not in GAITS or reason != "completed" or abs(hz-50) > 1e-6:
            raise ValueError(f"{path}: not a completed baseline 50 Hz case")
        if t.ndim != 1 or len(t) < 2 or ref.shape != (len(t),10) or sim.shape != ref.shape or kp.shape != (10,):
            raise ValueError(f"{path}: array dimensions invalid")
        if not all(np.isfinite(a).all() for a in (t, ref, sim, kp, vin)):
            raise ValueError(f"{path}: nonfinite data")
        if not np.allclose(t, np.arange(len(t))*DT, rtol=0, atol=1e-5):
            raise ValueError(f"{path}: expected timestamp k*0.02 s; no resampling")
        j = names.index(joint)
        ref, sim = ref[:,j].copy(), sim[:,j].copy()
        if kp[j] not in (16,32):
            raise ValueError(f"{path}: unsupported Kp {kp[j]}")
        if abs(ref[0]-sim[0]) > math.radians(2):
            raise ValueError(f"{path}: initial reference and simulation differ > 2 deg")
        zero = float(ref[0])
        return dict(path=str(path), gait=gait, joint=joint, t=t, ref=ref-zero,
                    sim=sim-zero, q0_rad=zero, kp=int(kp[j]), sim_voltage_v=vin)


def cases_from_path(path, joint):
    paths = [path/f"{g}.npz" for g in GAITS] if path.is_dir() else [path]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing: raise FileNotFoundError(f"Missing gait datasets: {missing}")
    cases = [load_case(p,joint) for p in paths]
    if path.is_dir() and tuple(c["gait"] for c in cases) != GAITS:
        raise ValueError("Folder gait metadata does not match names/order")
    return cases


def latest_sim_dataset(data_dir, joint):
    """Select the newest *complete* simulation suite, never a replay result.

    Backward compatible with old names, including gait_sim_test. A completed
    simulation manifest written after the six NPZ files is the commit marker.
    Validate all six files, even if the requested replay is a single gait.
    """
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Simulation data directory missing: {data_dir}")
    candidates = sorted(
        (p for p in data_dir.iterdir() if p.is_dir() and (p/"manifest.json").is_file()),
        key=lambda p: (p/"manifest.json").stat().st_mtime_ns,
        reverse=True,
    )
    for folder in candidates:
        try:
            manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
            if manifest.get("simulation_only") is not True or manifest.get("control_hz") != 50:
                continue
            if set(x["gait"] for x in manifest.get("runs", [])) != set(GAITS):
                continue
            cases = cases_from_path(folder, joint)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Skipping incomplete/invalid dataset {folder.name}: {exc}")
            continue
        return folder, cases
    raise FileNotFoundError(f"No complete 6-gait simulation dataset under {data_dir}. Run record_gait_sim.py first.")


class ServoBus:
    def __init__(self, packet, sid, ok):
        self.packet, self.sid, self.ok = packet, sid, ok
        self.owned = False
        self.config = None

    def checked(self, result, error, description):
        if result != self.ok or error:
            raise RuntimeError(f"{description}: comm={result}, status_error={error}")

    def read(self, addr, size=1):
        fn = self.packet.read1ByteTxRx if size == 1 else self.packet.read2ByteTxRx
        value, result, error = fn(self.sid, addr)
        self.checked(result,error,f"Read {addr}")
        return int(value)

    def torque(self, enable):
        result,error = self.packet.write1ByteTxRx(self.sid,40,int(enable))
        self.checked(result,error,f"Torque {enable}")
        if self.read(40) != int(enable):
            raise RuntimeError("Torque readback mismatch")

    def off(self):
        if self.owned:
            self.torque(0)
            self.owned = False

    def move(self, count):
        self.owned = True  # command could execute even if ACK is lost
        ts = time.perf_counter()
        result,error = self.packet.WritePosEx(self.sid,int(count),0,0)
        ta = time.perf_counter()
        self.checked(result,error,"WritePosEx")
        return ts,ta

    def preflight(self, kp):
        found = []
        for sid in range(1,15):
            model,result,error = self.packet.ping(sid)
            if result == self.ok:
                found.append((sid,int(model),int(error)))
        if found != [(self.sid,777,0)]:
            raise RuntimeError(f"Connect only selected STS3215; ID scan 1–14: {found}")
        expected = {0:3,1:10,5:self.sid,21:kp,22:0,23:0,30:1,
                    33:0,40:0,41:0,46:0,55:1,65:0,82:50,84:68,85:0}
        actual = {a:self.read(a,2 if a==46 else 1) for a in expected}
        bad = {a:(actual[a],v) for a,v in expected.items() if actual[a]!=v}
        phase = self.read(18)
        if phase & 12 != 12: bad[18] = (phase,"bits 2 and 3 set")
        if bad:
            raise RuntimeError(f"Firmware/profile mismatch: {bad}. Use existing verification, no EEPROM changes here.")
        lo,hi = self.read(9,2),self.read(11,2)
        if not 0<=lo<hi<=4095 or hi-lo<=2*MARGIN:
            raise RuntimeError(f"Unsupported position limits {lo}..{hi}")
        # Use firmware threshold and a conservative bench operating envelope.
        vmin,vmax = max(6.0,self.read(15)/10),min(8.2,self.read(14)/10)
        temp = self.read(13)-5
        if not (vmin<vmax and 35<=temp<=65):
            raise RuntimeError(f"Unexpected protection settings: {vmin}..{vmax} V, stop {temp} C")
        self.config = dict(regs=actual,phase=phase,min_count=lo,max_count=hi,
                           min_voltage_V=vmin,max_voltage_V=vmax,temp_stop_C=temp,
                           acceleration_multiplier=self.read(86),protection_flags=self.read(19))
        return self.config

    def feedback(self):
        ts = time.perf_counter()
        buf,result,error = self.packet.readTxRx(self.sid,56,10)
        ta = time.perf_counter()
        self.checked(result,error,"Read feedback")
        if len(buf)!=10: raise RuntimeError(f"Bad feedback length: {len(buf)}")
        pos = int(buf[0]|(buf[1]<<8))
        speed = int(self.packet.scs_tohost(buf[2]|(buf[3]<<8),15))
        v,temp,status = buf[6]/10.0,int(buf[7]),int(buf[9])
        c = self.config
        if not c["min_count"]<=pos<=c["max_count"] or status!=0:
            raise RuntimeError(f"Position/status alarm: pos={pos}, status={status}")
        # if not c["min_voltage_V"]<=v<=c["max_voltage_V"] or temp>=c["temp_stop_C"]:
        #     raise RuntimeError(f"Voltage/temperature alarm: {v} V, {temp} C")
        return dict(t=(ts+ta)/2,pos=pos,speed=speed,v=v,temp=temp,status=status,rtt=ta-ts)


def wait_until(deadline):
    while True:
        remaining = deadline-time.perf_counter()
        if remaining<=0: return
        if remaining>.002: time.sleep(remaining-.0015)


def goal_counts(case, anchor, direction, config):
    goals = anchor + np.rint(direction*case["ref"]/RAD).astype(np.int64)
    lo,hi = config["min_count"]+MARGIN,config["max_count"]-MARGIN
    if goals.min()<lo or goals.max()>hi:
        raise RuntimeError(f"Targets {goals.min()}..{goals.max()} exceed safe {lo}..{hi}. Power off and reposition shaft near center; no wrap/clipping.")
    return goals


FIELDS = ["sample","t_nominal_s","t_feedback_s","t_send_s","t_ack_s",
          "q_QPIK_rad","q_cmd_quantized_rad","q_sim_rad","q_real_rad",
          "goal_count","encoder_count","speed_raw","sim_voltage_V","voltage_V",
          "delta_voltage_V","temp_C","status","feedback_rtt_s"]


def rmse(x): return float(np.sqrt(np.mean(np.asarray(x,dtype=float)**2)))


def save_case(out, case, rows, metadata):
    name = case["gait"]
    with (out/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    if rows:
        r = {k:np.asarray([row[k] for row in rows],dtype=float) for k in FIELDS}
        dt = np.diff(r["t_send_s"])
        metadata.update(samples_recorded=len(rows),expected_samples=len(case["t"]),
            rmse_real_vs_sim_deg=math.degrees(rmse(r["q_real_rad"]-r["q_sim_rad"])),
            rmse_real_vs_command_deg=math.degrees(rmse(r["q_real_rad"]-r["q_QPIK_rad"])),
            peak_real_vs_sim_deg=math.degrees(float(np.max(np.abs(r["q_real_rad"]-r["q_sim_rad"])))),
            command_dt_mean_s=float(dt.mean()) if len(dt) else None,
            command_dt_min_s=float(dt.min()) if len(dt) else None,
            command_dt_max_s=float(dt.max()) if len(dt) else None,
            max_temp_C=float(r["temp_C"].max()),
            sim_voltage_V=case["sim_voltage_v"],
            real_voltage_mean_V=float(r["voltage_V"].mean()),
            real_voltage_min_V=float(r["voltage_V"].min()),
            real_voltage_max_V=float(r["voltage_V"].max()),
            mean_delta_voltage_V=float(r["delta_voltage_V"].mean()))
    (out/f"{name}.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    if not rows: return
    # Persist first, then plot. No plotting while the servo is energized.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(3,1,figsize=(11,9),sharex=True,layout="constrained")
    todeg = 180/math.pi
    ax[0].step(r["t_send_s"],r["q_cmd_quantized_rad"]*todeg,where="post",label="QP-IK command sent")
    ax[0].plot(r["t_nominal_s"],r["q_sim_rad"]*todeg,label="Newton joint (robot load)")
    ax[0].plot(r["t_feedback_s"],r["q_real_rad"]*todeg,label="Physical servo (no load)")
    ax[0].set_ylabel("Relative position (deg)")
    ax[1].plot(r["t_nominal_s"],(r["q_real_rad"]-r["q_QPIK_rad"])*todeg,label="Real - QP-IK")
    ax[1].plot(r["t_nominal_s"],(r["q_real_rad"]-r["q_sim_rad"])*todeg,label="Real - Newton")
    ax[1].set_ylabel("Tick-aligned error (deg)")
    ax[2].plot(r["t_nominal_s"],r["sim_voltage_V"],"--",label="Newton M5 supply (configured)")
    ax[2].plot(r["t_feedback_s"],r["voltage_V"],label="Servo supply (measured)")
    ax[2].set(xlabel="Time (s)",ylabel="Voltage (V)")
    for a in ax: a.legend(); a.grid(alpha=.25)
    fig.suptitle(f"{name} | {case['joint']} | {metadata['result']} | loaded simulation vs unloaded servo")
    fig.savefig(out/f"{name}.png",dpi=180); plt.close(fig)


def run_case(bus,case,direction,out):
    rows = []
    meta = dict(source=case["path"],gait=case["gait"],joint=case["joint"],
                servo_id=bus.sid,direction=direction,kp=case["kp"],
                initial_model_angle_rad=case["q0_rad"],sim_voltage_V=case["sim_voltage_v"],
                load="unloaded servo; Newton robot is loaded",
                sample_alignment="pre-command feedback at each tick; host timestamps recorded",
                result="aborted")
    failed = None
    try:
        config = bus.preflight(case["kp"]); meta["config"] = config
        before = bus.feedback(); anchor = before["pos"]; meta["anchor_count"] = anchor
        goals = goal_counts(case,anchor,direction,config)
        print(f"{case['gait']} anchor={anchor}, goals {goals.min()}..{goals.max()}",flush=True)
        # Initial goal is the current encoder position, not an absolute simulated angle.
        bus.move(anchor)
        if bus.read(40)==0: bus.torque(1)
        for _ in range(10):
            time.sleep(.03); fb=bus.feedback()
            if abs(fb["pos"]-anchor)>12:
                raise RuntimeError("Unexpected initial shaft motion")
        if abs(fb["speed"])>50: raise RuntimeError("Initial shaft not settled")
        if (bus.read(41),bus.read(85),bus.read(46,2),bus.read(55))!=(0,0,0,1):
            raise RuntimeError("Rate-only firmware profile no longer matches")
        start = time.perf_counter()+.05
        last_send = None
        for k,(t,target) in enumerate(zip(case["t"],goals)):
            due = start+float(t); wait_until(due)
            if time.perf_counter()-due>.008:
                raise RuntimeError(f"Missed 50 Hz tick {k}; no catch-up")
            fb = bus.feedback()
            # If the previous packet was slightly late, never send a catch-up burst.
            if last_send is not None:
                wait_until(last_send+.017)
            now = time.perf_counter()
            if now-due>.008 or (last_send is not None and now-last_send<.0169):
                raise RuntimeError(f"Late/bunched command at tick {k}; no catch-up")
            ts,ta = bus.move(target); last_send=ts
            rows.append(dict(sample=k,t_nominal_s=float(t),t_feedback_s=fb["t"]-start,
                t_send_s=ts-start,t_ack_s=ta-start,q_QPIK_rad=float(case["ref"][k]),
                q_cmd_quantized_rad=direction*(int(target)-anchor)*RAD,
                q_sim_rad=float(case["sim"][k]),q_real_rad=direction*(fb["pos"]-anchor)*RAD,
                goal_count=int(target),encoder_count=fb["pos"],speed_raw=fb["speed"],
                sim_voltage_V=case["sim_voltage_v"],voltage_V=fb["v"],
                delta_voltage_V=fb["v"]-case["sim_voltage_v"],
                temp_C=fb["temp"],status=fb["status"],feedback_rtt_s=fb["rtt"]))
            if ta>=due+DT: raise RuntimeError(f"ACK exceeded tick budget {k}")
        wait_until(start+len(goals)*DT); bus.feedback()
        meta["result"] = "completed"
    except BaseException as exc:
        failed=exc; meta["error"]=str(exc) or type(exc).__name__
    finally:
        try:
            bus.off(); meta["torque_off_verified"]=not bus.owned
        except Exception as exc:
            meta.update(torque_off_verified=False,result="aborted",cleanup_error=str(exc))
            print("TORQUE OFF NOT VERIFIED. Disconnect servo power immediately.",file=sys.stderr)
            if failed is None: failed=exc
        save_case(out,case,rows,meta)
    if failed is not None: raise failed
    print(f"{case['gait']}: complete; real-vs-sim RMSE {meta['rmse_real_vs_sim_deg']:.3f} deg, "
          f"voltage sim {case['sim_voltage_v']:.2f} V / real mean {meta['real_voltage_mean_V']:.2f} V",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=None,
                   help="One gait NPZ or six-gait folder; default selects latest complete simulation suite")
    p.add_argument("--data-dir",type=Path,default=ROOT/"data",
                   help="Parent directory to search for complete simulation suites")
    p.add_argument("--gait",choices=["all",*GAITS],default="all",
                   help="Replay all six or a single specified gait")
    p.add_argument("--joint",default="L_knee")
    p.add_argument("--id",type=int,default=9,dest="sid",choices=range(1,15))
    p.add_argument("--direction",type=int,choices=(-1,1),default=1,
                   help="Encoder direction relative to model")
    p.add_argument("--port",default="COM3")
    p.add_argument("--sdk",type=Path,default=DEFAULT_SDK)
    p.add_argument("--out",type=Path)
    p.add_argument("--execute",action="store_true",help="Actually move one secured unloaded servo")
    args=p.parse_args()
    if args.dataset is None:
        dataset,cases=latest_sim_dataset(args.data_dir,args.joint)
    else:
        dataset=args.dataset
        cases=cases_from_path(dataset,args.joint)
    if args.gait!="all":
        cases=[c for c in cases if c["gait"]==args.gait]
        if not cases:
            p.error(f"Selected dataset does not contain gait {args.gait}")
    print(f"Simulation source: {dataset.resolve()}",flush=True)
    for case in cases:
        x=np.degrees(case["ref"]); v=np.max(np.abs(np.diff(case["ref"])))/DT
        print(f"{case['gait']}: {len(x)} ticks, angle {x.min():.2f}..{x.max():.2f} deg, peak rate {v:.3f} rad/s, Kp={case['kp']}, M5 voltage={case['sim_voltage_v']:.2f} V")
    if not args.execute:
        print("PREVIEW ONLY. No serial access. Secure unloaded servo and check travel/direction before --execute.")
        return
    if not (args.sdk/"scservo_sdk").is_dir():
        raise FileNotFoundError(f"SDK missing: {args.sdk}; set --sdk to folder containing scservo_sdk")
    sys.path.insert(0,str(args.sdk))
    from scservo_sdk import PortHandler,sms_sts,COMM_SUCCESS
    out=args.out or ROOT/"data"/(
        f"gait_replay_servo_ID{args.sid:02d}_{args.joint}_"
        + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True,exist_ok=False)
    print(f"Output: {out}. One unloaded servo only. Ctrl+C aborts.",flush=True)
    port=PortHandler(args.port); packet=sms_sts(port); bus=ServoBus(packet,args.sid,COMM_SUCCESS)
    if not port.openPort(): raise RuntimeError(f"Cannot open {args.port}")
    try:
        if not port.setBaudRate(1000000): raise RuntimeError("Cannot set 1 Mbps baud")
        for i,case in enumerate(cases):
            run_case(bus,case,args.direction,out)
            if i<len(cases)-1: time.sleep(5.0)  # torque off, rest; recheck next case
    finally:
        try: bus.off()
        except Exception as exc:
            print(f"TORQUE OFF NOT VERIFIED: {exc}; disconnect servo power immediately.",file=sys.stderr)
        finally: port.closePort()


if __name__=="__main__":
    main()