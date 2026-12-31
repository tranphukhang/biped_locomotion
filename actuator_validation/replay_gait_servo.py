# RUN FROM biped_locomotion ROOT (conda activate biped_locomotion):
# 1. Preview latest complete Newton dataset, no serial or motion:
#    python -E actuator_validation/replay_gait_servo.py
# 2. Center the secured, UNLOADED servos one by one; verify and torque OFF:
#    python -E actuator_validation/replay_gait_servo.py --center
# 3. Read/check ID1..10, firmware, voltage, temperature and bus timing (no motion):
#    python -E actuator_validation/replay_gait_servo.py --check
# 4. First replay one gait on 10 secured UNLOADED servos, with rated supply:
#    python -E actuator_validation/replay_gait_servo.py --gait forward --execute
# 5. Replay all six gaits on 10 servos:
#    python -E actuator_validation/replay_gait_servo.py --execute
# 6. Reuse single-servo test:
#    python -E actuator_validation/replay_gait_servo.py --joint L_knee --id 9 --execute
# Optional: --dataset PATH, --port COM3, --sdk SDK_FOLDER, --out NEW_DIRECTORY
# Voltage/temperature software thresholds are logged as warnings by default.
# Optional: --strict-protection stops on confirmed out-of-range readings.
# Firmware alarm/status and communication errors ALWAYS stop.
# Default mapping: R1..5 = right leg, L6..10 = left leg (see ID_BY_JOINT).
# All direction signs +1 for unloaded bench test. Do not use on assembled legs.
"""50 Hz Newton QP-IK replay, ten unloaded STS3215 servos by default.

One Sync Write packet per control tick, independent timestamped feedback from
each servo. No EEPROM writes or gain/protection-limit changes. Each gait
starts at measured shaft positions, with relative model angles (no wrapping).
Abort and torque-off on firmware/status alarms, missed deadlines,
communication failures, or Ctrl+C. Host voltage/temperature thresholds are
warning-only by default; --strict-protection stops on confirmed violations.
Preview is the default. --center is a separate explicit, sequential motion
operation for unloaded shafts; --check remains read-only.
"""
from __future__ import annotations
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
GAITS = ("forward","backward","side-left","side-right","yaw-left","yaw-right")
ID_BY_JOINT = {
    "L_hip_yaw":6, "L_hip_roll":7, "L_hip_pitch":8, "L_knee":9, "L_ankle":10,
    "R_hip_yaw":1, "R_hip_roll":2, "R_hip_pitch":3, "R_knee":4, "R_ankle":5,
}
DT = .020
RAD = 2*math.pi/4096
MARGIN = 32
CENTER_COUNT = 2048
CENTER_TOL = 12
CENTER_INCREMENT = 24
CENTER_PERIOD = .05
CENTER_TIMEOUT = 20.0


def load_case(path, mapping):
    with np.load(path,allow_pickle=False) as d:
        required={"time_s","joint_names","q_ref_rad","q_sim_rad","expected_kp","control_hz","reason","sim_voltage_v"}
        if required-set(d.files): raise ValueError(f"{path}: missing {sorted(required-set(d.files))}")
        names=tuple(str(x) for x in d["joint_names"].tolist())
        if len(names)!=10 or set(names)!=set(ID_BY_JOINT):
            raise ValueError(f"{path}: wrong model joint names: {names}")
        t=np.asarray(d["time_s"],float)
        ref,sim=np.asarray(d["q_ref_rad"],float),np.asarray(d["q_sim_rad"],float)
        kp=np.asarray(d["expected_kp"],float)
        gait=str(d["gait"].item()) if "gait" in d else path.stem
        if (gait not in GAITS or str(d["reason"].item())!="completed"
            or float(d["control_hz"].item())!=50):
            raise ValueError(f"{path}: not a completed 50 Hz case")
        if t.ndim!=1 or len(t)<2 or ref.shape!=(len(t),10) or sim.shape!=ref.shape or kp.shape!=(10,):
            raise ValueError(f"{path}: incorrect dataset dimensions")
        vin=float(d["sim_voltage_v"].item())
        if not all(np.isfinite(x).all() for x in (t,ref,sim,kp,vin)):
            raise ValueError(f"{path}: nonfinite data")
        if not np.allclose(t,np.arange(len(t))*DT,rtol=0,atol=1e-5):
            raise ValueError(f"{path}: invalid control timestamps (expected 20 ms)")
        joints=list(mapping); idx=[names.index(j) for j in joints]
        ref,sim,kp=ref[:,idx].copy(),sim[:,idx].copy(),kp[idx].astype(int)
        if np.any(~np.isin(kp,[16,32])): raise ValueError(f"{path}: unexpected Kp={kp}")
        if np.max(np.abs(ref[0]-sim[0]))>math.radians(2):
            raise ValueError(f"{path}: initial sim and reference differ > 2 deg")
        q0=ref[0].copy()
        return dict(path=str(path),gait=gait,t=t,joints=joints,ids=[mapping[j] for j in joints],
                    ref=ref-q0,sim=sim-q0,q0=q0,kp=kp,vin=vin)


def cases_from_path(path,mapping):
    paths=[path/f"{g}.npz" for g in GAITS] if path.is_dir() else [path]
    missing=[str(p) for p in paths if not p.is_file()]
    if missing: raise FileNotFoundError(f"Missing gait datasets: {missing}")
    cases=[load_case(p,mapping) for p in paths]
    if path.is_dir() and tuple(c["gait"] for c in cases)!=GAITS:
        raise ValueError("Gait metadata does not match dataset file names")
    return cases


def latest_sim_dataset(data_dir,mapping):
    if not data_dir.is_dir(): raise FileNotFoundError(f"No data directory: {data_dir}")
    candidates=sorted((p for p in data_dir.iterdir() if p.is_dir() and (p/"manifest.json").is_file()),
                      key=lambda p:(p/"manifest.json").stat().st_mtime_ns,reverse=True)
    for folder in candidates:
        try:
            m=json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
            if m.get("simulation_only") is not True or m.get("control_hz")!=50: continue
            if {x["gait"] for x in m.get("runs",[])}!=set(GAITS): continue
            return folder,cases_from_path(folder,mapping)
        except (OSError,ValueError,KeyError,TypeError,EOFError) as e:
            print(f"Skipping invalid/incomplete dataset: {folder.name}: {e}")
    raise FileNotFoundError("No complete six-gait dataset. Run record_gait_sim.py first.")


class ServoBus:
    def __init__(self,packet,ok,strict_protection=False):
        self.packet,self.ok=packet,ok
        self.strict_protection=strict_protection
        self.owned=set()
        self.config={}

    def check_result(self,result,error,label):
        if result!=self.ok or error:
            raise RuntimeError(f"{label}: comm={result}, status_error={error}")

    def read(self,sid,addr,size=1):
        fn=self.packet.read1ByteTxRx if size==1 else self.packet.read2ByteTxRx
        value,result,error=fn(sid,addr)
        self.check_result(result,error,f"ID {sid}, read {addr}")
        return int(value)

    def torque(self,sid,enable):
        result,error=self.packet.write1ByteTxRx(sid,40,int(enable))
        self.check_result(result,error,f"ID {sid}, torque {enable}")
        if self.read(sid,40)!=int(enable): raise RuntimeError(f"ID {sid}: torque readback mismatch")

    def off(self):
        errors=[]
        for sid in sorted(self.owned.copy()):
            try:
                self.torque(sid,0)
                self.owned.remove(sid)
            except Exception as e:
                errors.append(f"ID {sid}: {e}")
        if errors:
            raise RuntimeError("Torque OFF not verified; disconnect servo power: "+"; ".join(errors))

    def sync_move(self,ids,goals):
        # Official FTServo SMS/STS Python API. Each add only stages bytes.
        # Exactly one broadcast transmission; it does not return per-ID ACKs.
        group=self.packet.groupSyncWrite
        group.clearParam()
        try:
            for sid,goal in zip(ids,goals):
                if not self.packet.SyncWritePosEx(sid,int(goal),0,0):
                    raise RuntimeError(f"Cannot add Sync Write ID {sid}")
            self.owned.update(ids) # any transmitted packet may enable torque
            ts=time.perf_counter()
            result=group.txPacket()
            te=time.perf_counter()
            self.check_result(result,0,"Sync Write")
            return ts,te
        finally:
            group.clearParam()

    def preflight(self,ids,kps):
        found={}
        for sid in range(1,15):
            model,result,error=self.packet.ping(sid)
            if result==self.ok: found[sid]=(int(model),int(error))
        if set(found)!=set(ids) or any(v!=(777,0) for v in found.values()):
            raise RuntimeError(f"Expected only IDs {sorted(ids)}, model777/status0. Scan 1..14: {found}")
        mismatches=[]
        configs={}
        for sid,kp in zip(ids,kps):
            expected={0:3,1:10,5:sid,21:int(kp),22:0,23:0,30:1,33:0,40:0,
                      41:0,46:0,55:1,65:0,82:50,84:68,85:0}
            actual={a:self.read(sid,a,2 if a==46 else 1) for a in expected}
            bad={a:(actual[a],v) for a,v in expected.items() if actual[a]!=v}
            phase=self.read(sid,18)
            if phase&12!=12: bad[18]=(phase,"bits 2 and 3 set")
            if bad: mismatches.append(f"ID {sid}: {bad}")
            lo,hi=self.read(sid,9,2),self.read(sid,11,2)
            if not 0<=lo<hi<=4095 or hi-lo<=2*MARGIN:
                raise RuntimeError(f"ID {sid}: unsupported position limits {lo}..{hi}")
            vmin=max(6.0,self.read(sid,15)/10)
            vmax=min(8.2,self.read(sid,14)/10)
            temp=self.read(sid,13)-5
            if not (vmin<vmax and 35<=temp<=65):
                raise RuntimeError(f"ID {sid}: unexpected protection settings")
            configs[sid]=dict(regs=actual,phase=phase,min_count=lo,max_count=hi,
                    min_voltage_V=vmin,max_voltage_V=vmax,temp_stop_C=temp,
                    acceleration_multiplier=self.read(sid,86),protection_flags=self.read(sid,19))
        if mismatches: raise RuntimeError("Firmware/profile mismatch (actual, expected):\n"+"\n".join(mismatches))
        self.config=configs
        print("PASS: model, IDs, Kp, EEPROM locked and rate-only profile all match.",flush=True)
        return configs

    def feedback(self,sid):
        t1=time.perf_counter()
        buf,result,error=self.packet.readTxRx(sid,56,10)
        t2=time.perf_counter()
        self.check_result(result,error,f"ID {sid}, feedback")
        if len(buf)!=10: raise RuntimeError(f"ID {sid}: bad feedback length")
        pos=int(buf[0]|(buf[1]<<8)); speed=int(self.packet.scs_tohost(buf[2]|(buf[3]<<8),15))
        v,temp,status=buf[6]/10.0,int(buf[7]),int(buf[9])
        c=self.config[sid]
        if not c["min_count"]<=pos<=c["max_count"] or status:
            raise RuntimeError(f"ID {sid}: position/status alarm pos={pos}, status={status}")
        # Preserve every sample, including isolated telemetry spikes.
        # Warning-only does not alter or mask any servo firmware status.
        v_warning=not c["min_voltage_V"]<=v<=c["max_voltage_V"]
        temp_warning=temp>=c["temp_stop_C"]
        v_confirm=v; temp_confirm=temp; reread=False
        if self.strict_protection and v_warning:
            reread=True; v_confirm=self.read(sid,62)/10
            if not c["min_voltage_V"]<=v_confirm<=c["max_voltage_V"]:
                raise RuntimeError(f"ID {sid}: confirmed voltage {v_confirm} V (raw sample {v})")
        if self.strict_protection and temp_warning:
            reread=True; temp_confirm=self.read(sid,63)
            if temp_confirm>=c["temp_stop_C"]:
                raise RuntimeError(f"ID {sid}: confirmed high temperature {temp_confirm} C")
        return dict(t=(t1+t2)/2,pos=pos,speed=speed,v=v,temp=temp,status=status,
                    v_confirm=v_confirm,temp_confirm=temp_confirm,reread=reread,rtt=t2-t1,
                    v_warning=v_warning,temp_warning=temp_warning)

    def batch_feedback(self,ids):
        return [self.feedback(sid) for sid in ids]

    def measure_read_budget(self,ids):
        elapsed=[]
        for _ in range(10):
            t0=time.perf_counter(); self.batch_feedback(ids); elapsed.append(time.perf_counter()-t0)
            time.sleep(.005)
        worst=max(elapsed)
        print(f"Feedback {len(ids)} IDs: mean {np.mean(elapsed)*1000:.2f}, worst {worst*1000:.2f} ms",flush=True)
        if worst>.014:
            raise RuntimeError("Feedback cycle exceeds 14 ms with torque OFF; not enough budget for 50 Hz. Check bus/USB timing.")
        return min(.016,max(.003,worst+.002))


def wait_until(deadline):
    while True:
        remaining=deadline-time.perf_counter()
        if remaining<=0:return
        if remaining>.002: time.sleep(remaining-.0015)


def goals_for(case,anchor,directions,config):
    goals=anchor[None,:]+np.rint(case["ref"]*directions[None,:]/RAD).astype(np.int64)
    for j,sid in enumerate(case["ids"]):
        lo,hi=config[sid]["min_count"]+MARGIN,config[sid]["max_count"]-MARGIN
        if goals[:,j].min()<lo or goals[:,j].max()>hi:
            raise RuntimeError(f"ID {sid}: targets {goals[:,j].min()}..{goals[:,j].max()} outside {lo}..{hi}; Run --center with secured, unloaded servos, then --check again.")
    return goals


def center_servos(bus,cases,directions):
    """Separate sequential homing; no EEPROM writes or simultaneous movement."""
    c=cases[0]; ids=c["ids"]
    bus.preflight(ids,c["kp"])
    center=np.full(len(ids),CENTER_COUNT,dtype=np.int64)
    # Check entire replay fits even with residual centering tolerance.
    for case in cases:
        goals_for(case,center-CENTER_TOL,directions,bus.config)
        goals_for(case,center+CENTER_TOL,directions,bus.config)
    print("CENTER: secure all free shafts; one servo moves at a time. Ctrl+C stops.",flush=True)
    for sid in ids:
        initial=bus.feedback(sid)
        current=initial["pos"]
        print(f"ID {sid}: encoder {current} -> {CENTER_COUNT}",flush=True)
        if abs(current-CENTER_COUNT)<=CENTER_TOL:
            continue
        # Stage the actual starting position before enabling torque.
        # Increment goal gradually, with bounded tracking error.
        try:
            bus.sync_move([sid],[current])
            if bus.read(sid,40)==0: bus.torque(sid,1)
            time.sleep(CENTER_PERIOD)
            if abs(bus.feedback(sid)["pos"]-current)>CENTER_TOL:
                raise RuntimeError(f"ID {sid}: unexpected motion at initial anchor")
            deadline=time.perf_counter()+CENTER_TIMEOUT
            goal=current
            settled=0
            while time.perf_counter()<deadline:
                f=bus.feedback(sid)
                if abs(f["pos"]-goal)<=2*CENTER_INCREMENT:
                    delta=CENTER_COUNT-goal
                    if delta:
                        goal+=max(-CENTER_INCREMENT,min(CENTER_INCREMENT,delta))
                        bus.sync_move([sid],[goal])
                        settled=0
                    elif abs(f["pos"]-CENTER_COUNT)<=CENTER_TOL and abs(f["speed"])<=50:
                        settled+=1
                        if settled>=3: break
                    else:
                        settled=0
                else:
                    settled=0
                time.sleep(CENTER_PERIOD)
            else:
                raise RuntimeError(f"ID {sid}: center timeout, last encoder={f['pos']}, goal={goal}")
        finally:
            bus.off()
        actual=bus.feedback(sid)["pos"]
        if abs(actual-CENTER_COUNT)>CENTER_TOL:
            raise RuntimeError(f"ID {sid}: center readback {actual} outside tolerance after torque OFF")
        print(f"PASS ID {sid}: encoder {actual}, torque OFF",flush=True)
    # Read all again after the last move, not just each immediate readback.
    fb=bus.batch_feedback(ids)
    actual=np.array([f["pos"] for f in fb],dtype=np.int64)
    for i,sid in enumerate(ids):
        if abs(actual[i]-CENTER_COUNT)>CENTER_TOL or bus.read(sid,40)!=0:
            raise RuntimeError(f"ID {sid}: final center/torque verification failed, encoder={actual[i]}")
    for case in cases: goals_for(case,actual,directions,bus.config)
    print("PASS center: "+", ".join(f"ID {sid}={v}" for sid,v in zip(ids,actual))
          +"; all torque OFF. Run --check next.",flush=True)


FIELDS=["sample","joint","servo_id","t_nominal_s","t_feedback_s","t_send_s","t_tx_end_s",
        "q_QPIK_rad","q_cmd_quantized_rad","q_sim_rad","q_sim_at_feedback_rad","q_real_rad",
        "goal_count","encoder_count","speed_raw","sim_voltage_V","voltage_V","delta_voltage_V",
        "voltage_confirm_V","temp_C","temp_confirm_C","status","reread","voltage_warning","temp_warning","feedback_rtt_s"]


def rmse_deg(x): return float(np.rad2deg(np.sqrt(np.mean(np.asarray(x)**2))))


def save_case(out,case,rows,meta):
    name=case["gait"]
    with (out/f"{name}.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    groups=[]
    for j,sid in zip(case["joints"],case["ids"]):
        v=[r for r in rows if r["servo_id"]==sid]
        if not v: continue
        x={k:np.array([r[k] for r in v],float) for k in FIELDS if k!="joint"}
        q=x["q_real_rad"]
        groups.append((j,sid,x))
        meta.setdefault("joint_metrics",[]).append(dict(joint=j,servo_id=sid,samples=len(v),
            rmse_real_vs_sim_tick_deg=rmse_deg(q-x["q_sim_rad"]),
            rmse_real_vs_sim_time_aligned_deg=rmse_deg(q-x["q_sim_at_feedback_rad"]),
            rmse_real_vs_command_tick_deg=rmse_deg(q-x["q_QPIK_rad"]),
            peak_real_vs_sim_tick_deg=float(np.rad2deg(np.max(np.abs(q-x["q_sim_rad"])))),
            mean_voltage_V=float(x["voltage_V"].mean()),min_voltage_V=float(x["voltage_V"].min()),
            max_voltage_V=float(x["voltage_V"].max()),max_temp_C=float(x["temp_C"].max()),
            reread_count=int(x["reread"].sum()),
            voltage_warning_samples=int(x["voltage_warning"].sum()),
            temp_warning_samples=int(x["temp_warning"].sum())))
    meta["samples_recorded_total"]=len(rows)
    meta["completed_ticks"]=len(rows)//len(case["ids"])
    if groups:
        t=groups[0][2]["t_send_s"]; dt=np.diff(t)
        if len(dt):
            meta.update(command_dt_mean_s=float(dt.mean()),command_dt_min_s=float(dt.min()),command_dt_max_s=float(dt.max()))
    (out/f"{name}.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    if not groups:return
    # All data persisted, torque already OFF, before importing/plotting.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n=len(groups); nc=2 if n>1 else 1; nr=(n+nc-1)//nc
    fig,axes=plt.subplots(nr,nc,figsize=(14 if n>1 else 9,3*nr),sharex=True,squeeze=False,layout="constrained")
    for ax,(j,sid,x) in zip(axes.flat,groups):
        ax.step(x["t_send_s"],np.rad2deg(x["q_cmd_quantized_rad"]),where="post",label="QP-IK cmd")
        ax.plot(x["t_nominal_s"],np.rad2deg(x["q_sim_rad"]),label="Newton (loaded)")
        ax.plot(x["t_feedback_s"],np.rad2deg(x["q_real_rad"]),label="Servo (unloaded)")
        ax.set_title(f"{j} | ID {sid}"); ax.set_ylabel("Relative angle (deg)"); ax.grid(alpha=.25)
    for ax in list(axes.flat)[n:]: ax.set_visible(False)
    axes.flat[0].legend(loc="best",fontsize=8)
    fig.supxlabel("Time (s)");fig.suptitle(f"{name}: {meta['result']} | position")
    fig.savefig(out/f"{name}_positions.png",dpi=160);plt.close(fig)

    fig,ax=plt.subplots(2,1,figsize=(12,7),sharex=True,layout="constrained")
    first=groups[0][2]
    ax[0].plot(first["t_nominal_s"],first["sim_voltage_V"],"k--",label="Newton M5 configured Vin")
    for j,sid,x in groups:
        ax[0].plot(x["t_feedback_s"],x["voltage_V"],label=f"ID{sid}",lw=.9)
        ax[1].plot(x["t_feedback_s"],np.rad2deg(x["q_real_rad"]-x["q_sim_at_feedback_rad"]),label=f"ID{sid}",lw=.9)
    ax[0].set_ylabel("Voltage (V)");ax[1].set(xlabel="Time (s)",ylabel="Real - Newton (deg)")
    for a in ax:a.grid(alpha=.25);a.legend(ncol=3,fontsize=8)
    fig.suptitle(f"{name}: voltage and time-aligned error (different loads)")
    fig.savefig(out/f"{name}_voltage_error.png",dpi=160);plt.close(fig)


def run_case(bus,case,directions,out):
    ids=case["ids"];rows=[]; failed=None
    meta=dict(source=case["path"],gait=case["gait"],joints=case["joints"],servo_ids=ids,
              directions=list(map(int,directions)),kp=case["kp"].tolist(),sim_voltage_V=case["vin"],
              expected_ticks=len(case["t"]),expected_samples=len(case["t"])*len(ids),
              load="Unloaded real servos vs loaded Newton robot",
              timing="Single broadcast Sync Write at 50 Hz. Each feedback independently timestamped before command.",
              result="aborted", host_voltage_temp_policy=("strict" if bus.strict_protection else "warning_only"))
    try:
        config=bus.preflight(ids,case["kp"]);meta["config"]=config
        lead=bus.measure_read_budget(ids); meta["feedback_lead_s"]=lead
        before=bus.batch_feedback(ids);anchor=np.array([f["pos"] for f in before],int)
        meta["anchors_count"]=anchor.tolist()
        goals=goals_for(case,anchor,directions,config)
        for j,sid in enumerate(ids): print(f"ID {sid} anchor={anchor[j]}, goals {goals[:,j].min()}..{goals[:,j].max()}")
        # Current shaft positions are the only initial goals; no homing move.
        bus.sync_move(ids,anchor)
        for sid in ids:
            if bus.read(sid,40)==0: bus.torque(sid,1)
        for _ in range(10):
            time.sleep(.03);fb=bus.batch_feedback(ids)
            if np.max(np.abs(np.array([f["pos"] for f in fb])-anchor))>12:
                raise RuntimeError("Unexpected shaft motion at initial anchor")
        if max(abs(f["speed"]) for f in fb)>50:
            raise RuntimeError("One or more shafts not settled")
        start=time.perf_counter()+.08;last_send=None
        for k,t in enumerate(case["t"]):
            due=start+float(t)
            wait_until(due-lead)
            if time.perf_counter()>due+.008: raise RuntimeError(f"Missed feedback window {k}")
            feedback=bus.batch_feedback(ids)
            wait_until(due)
            if last_send is not None:wait_until(last_send+.017)
            now=time.perf_counter()
            if now>due+.008:raise RuntimeError(f"Missed 50 Hz Sync Write tick {k}, no catch-up")
            ts,te=bus.sync_move(ids,goals[k]);last_send=ts
            for j,(sid,f) in enumerate(zip(ids,feedback)):
                tf=f["t"]-start
                qs=float(np.interp(tf,case["t"],case["sim"][:,j]))
                rows.append(dict(sample=k,joint=case["joints"][j],servo_id=sid,t_nominal_s=float(t),
                    t_feedback_s=tf,t_send_s=ts-start,t_tx_end_s=te-start,
                    q_QPIK_rad=float(case["ref"][k,j]),
                    q_cmd_quantized_rad=float(directions[j]*(goals[k,j]-anchor[j])*RAD),
                    q_sim_rad=float(case["sim"][k,j]),q_sim_at_feedback_rad=qs,
                    q_real_rad=float(directions[j]*(f["pos"]-anchor[j])*RAD),
                    goal_count=int(goals[k,j]),encoder_count=f["pos"],speed_raw=f["speed"],
                    sim_voltage_V=case["vin"],voltage_V=f["v"],delta_voltage_V=f["v"]-case["vin"],
                    voltage_confirm_V=f["v_confirm"],temp_C=f["temp"],temp_confirm_C=f["temp_confirm"],
                    status=f["status"],reread=int(f["reread"]),
                    voltage_warning=int(f["v_warning"]),temp_warning=int(f["temp_warning"]),feedback_rtt_s=f["rtt"]))
            if te>=due+DT:raise RuntimeError(f"Sync Write exceeded tick budget {k}")
        wait_until(start+len(goals)*DT);bus.batch_feedback(ids)
        meta["result"]="completed"
    except BaseException as e:
        failed=e;meta["error"]=str(e) or type(e).__name__
    finally:
        try: bus.off();meta["torque_off_verified"]=not bus.owned
        except Exception as e:
            meta.update(result="aborted",torque_off_verified=False,cleanup_error=str(e))
            print(str(e),file=sys.stderr)
            if failed is None:failed=e
        save_case(out,case,rows,meta)
    if failed is not None:raise failed
    print(f"PASS {case['gait']}: {len(rows)} samples, {len(ids)} servos, torque OFF",flush=True)
    for j in meta.get("joint_metrics",[]):
        if j["voltage_warning_samples"] or j["temp_warning_samples"]:
            print(f"WARNING ID {j['servo_id']}: voltage {j['voltage_warning_samples']} samples, temperature {j['temp_warning_samples']} samples outside host limits.",flush=True)
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,default=None)
    p.add_argument("--data-dir",type=Path,default=ROOT/"data")
    p.add_argument("--gait",choices=["all",*GAITS],default="all")
    p.add_argument("--joint",choices=list(ID_BY_JOINT),default=None,help="Single-joint mode; omit to use all 10")
    p.add_argument("--id",type=int,choices=range(1,15),default=None,help="Override ID in single-joint mode")
    p.add_argument("--direction",type=int,choices=(-1,1),default=1,help="Sign of raw rotation (all +1 recommended for unloaded bench)")
    p.add_argument("--directions",type=int,nargs=10,choices=(-1,1),default=None,help="Signs ordered as printed model joint mapping (10-mode only)")
    p.add_argument("--port",default="COM3");p.add_argument("--sdk",type=Path,default=DEFAULT_SDK)
    p.add_argument("--out",type=Path)
    p.add_argument("--strict-protection",action="store_true",help="Stop on confirmed host voltage/temperature threshold violations; default logs warnings only")
    action=p.add_mutually_exclusive_group()
    action.add_argument("--center",action="store_true",help="Sequentially center secured, UNLOADED shafts at encoder 2048; verify torque OFF")
    action.add_argument("--check",action="store_true",help="Read-only hardware preflight and bandwidth; no motion")
    action.add_argument("--execute",action="store_true",help="Run one or ten secured UNLOADED servos")
    a=p.parse_args()
    if a.joint:
        if a.directions:p.error("--directions is for 10 joints")
        mapping={a.joint:(a.id if a.id is not None else ID_BY_JOINT[a.joint])}
    else:
        if a.id is not None:p.error("--id requires --joint")
        mapping=ID_BY_JOINT.copy()
    directions=np.asarray(a.directions if a.directions else [a.direction]*len(mapping),int)
    if a.dataset is None:dataset,cases=latest_sim_dataset(a.data_dir,mapping)
    else:dataset=a.dataset;cases=cases_from_path(dataset,mapping)
    if a.gait!="all":
        cases=[c for c in cases if c["gait"]==a.gait]
        if not cases:p.error("Requested gait not in dataset")
    print(f"Simulation source: {dataset.resolve()} | {len(mapping)} joints")
    for j,sid,sign in zip(mapping,mapping.values(),directions):print(f"{j}: ID {sid}, sign {sign}")
    for c in cases:
        excursion=np.rad2deg(np.ptp(c["ref"],axis=0))
        rate=np.max(np.abs(np.diff(c["ref"],axis=0)),axis=0)/DT
        print(f"{c['gait']}: {len(c['t'])} ticks, Vin={c['vin']:.2f} V, max excursion={excursion.max():.2f} deg, peak cmd rate={rate.max():.3f} rad/s; Kp={c['kp'].tolist()}")
    if not (a.check or a.execute or a.center):
        print("PREVIEW ONLY: no serial access. Use --center if needed, --check, then --execute.");return
    if not (a.sdk/"scservo_sdk").is_dir():
        raise FileNotFoundError(f"SDK folder not found: {a.sdk}; set --sdk to containing folder")
    sys.path.insert(0,str(a.sdk))
    from scservo_sdk import PortHandler,sms_sts,COMM_SUCCESS
    port=PortHandler(a.port);packet=sms_sts(port);bus=ServoBus(packet,COMM_SUCCESS,strict_protection=a.strict_protection)
    if not port.openPort():raise RuntimeError(f"Cannot open {a.port}")
    try:
        if not port.setBaudRate(1000000):raise RuntimeError("Cannot set 1 Mbps")
        if a.check:
            c=cases[0];bus.preflight(c["ids"],c["kp"]);bus.measure_read_budget(c["ids"])
            f=bus.batch_feedback(c["ids"]);anchor=np.array([x["pos"] for x in f])
            for i,sid in enumerate(c["ids"]):
                print(f"ID {sid}: encoder={f[i]['pos']}, voltage={f[i]['v']:.1f} V, temp={f[i]['temp']} C, voltage warning={f[i]['v_warning']}, temperature warning={f[i]['temp_warning']}")
            for case in cases:goals_for(case,anchor,directions,bus.config)
            print("PASS read-only preflight. No torque/motion commands sent.")
            return
        if not hasattr(packet,"SyncWritePosEx") or not hasattr(packet,"groupSyncWrite"):
            raise RuntimeError("SCServo SDK lacks Sync Write API")
        if a.center:
            center_servos(bus,cases,directions)
            return
        tag="10joints" if len(mapping)==10 else f"ID{next(iter(mapping.values())):02d}_{next(iter(mapping))}"
        out=a.out or ROOT/"data"/(f"gait_replay_servo_{tag}_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
        out.mkdir(parents=True,exist_ok=False)
        print(f"Output {out}; keep ALL servos secured, unloaded, on correctly rated power; Ctrl+C aborts.")
        results=[]
        for i,case in enumerate(cases):
            results.append(run_case(bus,case,directions,out))
            (out/"summary.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
            if i<len(cases)-1:time.sleep(5.0)
    finally:
        try:bus.off()
        except Exception as e: print(str(e),file=sys.stderr)
        finally:port.closePort()


if __name__=="__main__":
    main()