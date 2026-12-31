"""Offline, no-load STS3215 M5 validation on Isaac Lab 3.1 / Newton MJWarp.
Run at biped_locomotion root:
    python -E actuator_validation/replay_newton.py
No hardware access; no changes to the robot baseline or installed libraries.
The drive is Isaac Lab's native DriveBam. Only the firmware command profile
and experimental arrival times are applied outside it.

Acceleration profile adapted from Rhoban/bam v1.2.0, bam/feetech/actuator.py
(Copyright 2025 Marc Duclusaud & Gregoire Passault, Apache-2.0).
https://github.com/Rhoban/bam/blob/v1.2.0/bam/feetech/actuator.py
"""
import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
DT = 0.0005
RAD = 2 * np.pi / 4096
VMAX = 5.1109355980623965
ARMATURE = 0.02160563221423854
BAM_NAMES = ["steps", "half_sine", "up_and_down", "sin_sin", "sin_time_square"]
AMP_NAMES = [f"sine_A{a:02d}" for a in (10, 20, 30, 45, 60)]
KPS = (32, 16)
# BAM 1.2.0 MuJoCo does not clip the motor torque to the stall torque.
# Use a non-binding cap in this OFFLINE replay ONLY; verify it never binds.
# The robot's original actuator and joint effort limits are not changed.
BENCH_EFFORT_CAP = 10.0


@dataclass
class Case:
    prefix: str
    meta: dict
    c: np.ndarray
    f: np.ndarray
    arrival: np.ndarray
    acc: float


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def load_cases(suite, delay_mode, delay_ms):
    cases = {}
    for mf in sorted(suite.glob("*_config.json")):
        m = json.loads(mf.read_text(encoding="utf-8"))
        if not m.get("completed") or m.get("load") != "unloaded":
            raise ValueError(f"Incomplete/non-unloaded case: {mf}")
        if m["kd"] != 0 or m["ki"] != 0 or m.get("mode", 0) != 0:
            raise ValueError(f"Firmware configuration mismatch: {mf}")
        if m.get("bam_version") != "1.2.0":
            raise ValueError(f"Expected BAM 1.2.0 data: {mf}")
        p = mf.name.removesuffix("_config.json")
        c = np.atleast_1d(np.genfromtxt(suite / f"{p}_commands.csv",
                                     names=True, delimiter=","))
        f = np.atleast_1d(np.genfromtxt(suite / f"{p}_feedback.csv",
                                     names=True, delimiter=","))
        for arr, names in ((c, ("t_s", "q_ref_rad")),
                           (f, ("t_s", "q_rad", "q_ref_rad", "speed_raw",
                                "voltage_V", "status"))):
            for name in names:
                if name not in arr.dtype.names or not np.isfinite(arr[name]).all():
                    raise ValueError(f"Missing/non-finite {name}: {p}")
            if len(arr) < 2 or np.any(np.diff(arr["t_s"]) <= 0):
                raise ValueError(f"Non-monotonic timestamps: {p}")
        if np.any(f["status"] != 0):
            raise ValueError(f"Servo status error in {p}")
        if len(c) != 300 or len(f) != 1200:
            raise ValueError(f"Expected 300 commands / 1200 samples in {p}")
        if delay_mode == "estimated":
            ack = c["t_ack_s"]
            rtt = ack - c["t_s"]
            arrival = (ack + c["t_s"]) / 2
            if (not np.isfinite(rtt).all() or np.any(rtt < 0)
                    or not np.allclose(c["command_rtt_s"], rtt, atol=1e-7, rtol=0)
                    or not np.allclose(c["estimated_delay_s"], rtt/2, atol=1e-7, rtol=0)
                    or not np.allclose(c["t_arrival_est_s"], arrival, atol=1e-7, rtol=0)):
                raise ValueError(f"Inconsistent timing columns: {p}")
        else:
            arrival = c["t_s"] + delay_ms/1000
        if np.any(np.diff(arrival) <= 0):
            raise ValueError(f"Non-monotonic arrival times: {p}")
        if not np.allclose(f["t_s"], (f["t_read_start_s"]+f["t_read_end_s"])/2,
                           atol=1e-7, rtol=0):
            raise ValueError(f"Inconsistent feedback timestamp: {p}")
        a = float(m["acceleration"])
        amax = float(m["maximum_acceleration"])
        mult = float(m["acceleration_multiplier"])
        units = mult*amax if a == 0 else min(a, amax) if amax > 0 else a
        acc = units*100*RAD
        if not math.isfinite(acc) or acc <= 0:
            raise ValueError(f"Invalid acceleration profile: {p}")
        key = (int(m["kp"]), m["trajectory"])
        if key in cases:
            raise ValueError(f"Duplicate case: {key}")
        cases[key] = Case(p, m, c, f, arrival, acc)
    expected = {(kp, name) for name in BAM_NAMES+AMP_NAMES for kp in KPS}
    if set(cases) != expected:
        raise ValueError(f"Missing/unexpected cases: {expected-set(cases)} / {set(cases)-expected}")
    return [cases[kp, name] for name in BAM_NAMES+AMP_NAMES for kp in KPS]


def build_schedule(cases, profiles, voltage):
    """Batched independent commanded shaft trajectories. No servo feedback is
    used to drive the model except the initial q/dq and recorded supply voltage."""
    runs = [(case, p) for case in cases for p in profiles]
    n = math.ceil(max(r.f["t_s"][-1] for r, _ in runs)/DT)
    t = np.arange(n + 1, dtype=np.float64)*DT
    qtarget, volts = [], []
    for c, _ in runs:
        idx = np.searchsorted(c.arrival, t[:-1], side="right")-1
        qtarget.append(np.where(idx >= 0, c.c["q_ref_rad"][np.maximum(idx, 0)], 0.0))
        fv = c.f["voltage_V"]
        vi = np.clip(np.searchsorted(c.f["t_s"], t[:-1], side="right")-1, 0, len(fv)-1)
        volts.append(fv[vi] if voltage == "measured" else np.full(n, np.median(fv)))
    targets = np.column_stack(qtarget)
    volts = np.column_stack(volts)
    q0 = np.array([c.f["q_rad"][0] for c, _ in runs])
    dq0 = np.array([c.f["speed_raw"][0]*RAD for c, _ in runs])
    accel = np.array([c.acc for c, _ in runs])
    use_acc = np.array([p == "accel" for _, p in runs])
    # External firmware profile: reference is initialized to measured position.
    # The repo rate-only profile holds the first tick; BAM's accel version
    # advances on the first nominal physics step (MujocoController.update).
    refs = np.empty_like(targets)
    qref = q0.copy()
    dqref = np.zeros_like(qref)
    for k, target in enumerate(targets):
        rate = qref + np.clip(target - qref, -VMAX*DT, VMAX*DT)
        if k == 0:
            rate = qref.copy()
        # Discrete minimum-time braking profile, as in BAM v1.2.0.
        error = target - qref
        dv = accel * DT
        distance = np.abs(error)/(dv*DT)
        steps = np.floor(np.sqrt(0.25 + 2*distance) - 0.5)
        speed = (distance/(steps+1.0)+steps/2.0)*dv
        wanted = np.clip(np.sign(error)*speed, -VMAX, VMAX)
        new_dq = dqref + np.clip(wanted-dqref, -dv, dv)
        new_q = qref + new_dq*DT
        qref = np.where(use_acc, new_q, rate)
        dqref = np.where(use_acc, new_dq, (rate-refs[k-1])/DT if k else 0.0)
        refs[k] = qref
    if not np.isfinite(refs).all():
        raise RuntimeError("Non-finite profile")
    refvel = np.diff(np.vstack([q0, refs]),axis=0)/DT
    if np.max(np.abs(refvel)) > VMAX+1e-7:
        raise RuntimeError("Reference velocity bound violated")
    refacc = np.diff(np.vstack([np.zeros_like(q0), refvel]),axis=0)/DT
    if np.any(use_acc) and np.any(np.abs(refacc[:,use_acc]) > accel[use_acc]+1e-6):
        raise RuntimeError("Reference acceleration bound violated")
    print(f"Prepared {len(runs)} independent runs, {n} physics steps", flush=True)
    print(f"Profile max reference velocity = {np.max(np.abs(refvel)):.6f} rad/s", flush=True)
    if use_acc.any():
        print(f"Accel profile max acceleration = {np.max(np.abs(refacc[:,use_acc])):.6f} rad/s^2", flush=True)
    return runs, t, refs, volts, q0, dq0


def make_bench_usd(path):
    """An unloaded 1-DOF fixed-base asset, with the same shaft inertia as
    the MuJoCo replay. No collision shapes, gravitational or applied loads."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Servo").GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.ArticulationRootAPI.Apply(root)
    for name, mass, inertia in (("base", 0.001, 1e-6), ("shaft", 1e-6, 1e-9)):
        prim = UsdGeom.Xform.Define(stage, f"/Servo/{name}").GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mp = UsdPhysics.MassAPI.Apply(prim)
        mp.CreateMassAttr(mass)
        mp.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
        mp.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia, inertia, inertia))
        mp.CreatePrincipalAxesAttr(Gf.Quatf(1, Gf.Vec3f(0, 0, 0)))
        # Non-colliding visualization; explicit mass/inertia above takes precedence.
        geom = UsdGeom.Cube.Define(stage, f"/Servo/{name}/visual")
        geom.CreateSizeAttr(0.005)
    fixed = UsdPhysics.FixedJoint.Define(stage, "/Servo/root_fixed")
    fixed.CreateBody1Rel().SetTargets([Sdf.Path("/Servo/base")])
    hinge = UsdPhysics.RevoluteJoint.Define(stage, "/Servo/shaft_joint")
    hinge.CreateBody0Rel().SetTargets([Sdf.Path("/Servo/base")])
    hinge.CreateBody1Rel().SetTargets([Sdf.Path("/Servo/shaft")])
    hinge.CreateAxisAttr("Z")
    # Wide limits are outside this test; no contact or limit torque.
    hinge.CreateLowerLimitAttr(-179.9)
    hinge.CreateUpperLimitAttr(179.9)
    for joint in (fixed, hinge):
        joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1, Gf.Vec3f(0, 0, 0)))
        joint.CreateLocalRot1Attr(Gf.Quatf(1, Gf.Vec3f(0, 0, 0)))
    stage.GetRootLayer().Save()


def run_native(args, out, runs, t, refs, volts, q0, dq0):
    import torch
    import warp as wp
    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.assets import ArticulationCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import instantiate
    from isaaclab.actuators import BamActuatorCfg
    from isaaclab.actuators.newton import read_group_parameter, write_group_parameter
    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
    # Reuse the repo's exact identified coefficients, not a different motor.
    from master_thesis.newton_backend.robot_cfg import make_motor_cfg, ARMATURE as REPO_ARMATURE

    if not math.isclose(REPO_ARMATURE, ARMATURE, rel_tol=1e-9):
        raise RuntimeError("Repo M5 armature mismatch")
    motor = make_motor_cfg()
    expected_motor = {
        "model":"m5", "kt":1.2717402321162192, "resistance":2.74580169718352,
        "error_gain":0.166*1.1558830785746244, "max_pwm":0.97, "max_current":0.0,
        "friction_base":0.05286249893910219, "friction_viscous":0.02875750675061869,
        "friction_stribeck":7.453456393946817e-09, "dtheta_stribeck":0.3714206936630544,
        "alpha":9.999957365013934, "load_friction_motor":0.03890079636876726,
        "load_friction_external":0.24078091046614414,
        "load_friction_motor_stribeck":1.103364634592961e-08,
        "load_friction_external_stribeck":0.14920078266091807,
    }
    for key, value in expected_motor.items():
        actual = getattr(motor, key)
        if (actual != value if isinstance(value,str) else
                not math.isclose(float(actual),value,rel_tol=1e-8,abs_tol=1e-12)):
            raise RuntimeError(f"Repo motor fit differs: {key}={actual}, expected {value}")

    asset = out / "unloaded_shaft.usda"
    if asset.exists():
        asset.unlink()  # generated test fixture only
    make_bench_usd(asset)
    device = args.device or "cuda:0"
    sim_cfg = SimulationCfg(
        device=device, dt=DT, gravity=(0.,0.,0.), use_newton_actuators=True,
        physics=NewtonCfg(num_substeps=1, solver_cfg=MJWarpSolverCfg(
            solver="newton", integrator="implicitfast", cone="elliptic",
            iterations=100, ls_iterations=50, tolerance=1e-10, impratio=1.0,
            use_mujoco_contacts=True, enable_multiccd=False, njmax=128, nconmax=32)),
    )
    scene_cfg = InteractiveSceneCfg(num_envs=len(runs), env_spacing=0.5)
    scene_cfg.servo = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Servo",
        spawn=sim_utils.UsdFileCfg(usd_path=str(asset)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={"shaft_joint":0.0},
                                                   joint_vel={"shaft_joint":0.0}),
        joint_ordering=("shaft_joint",),
        actuators={"servo": BamActuatorCfg(
            joint_names_expr=["shaft_joint"], motor=motor, armature=ARMATURE,
            kp_fw=32.0, vin=float(np.median(volts)), vin_drop_gain_range=(0.,0.),
            min_delay=0, max_delay=0, actuator_effort_limit=BENCH_EFFORT_CAP,
            joint_effort_limit=BENCH_EFFORT_CAP, stiff_frictionloss=False)},
    )

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        sim = SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg)
        sim.reset()
        robot = scene["servo"]
        if robot.num_joints != 1 or tuple(robot.joint_names) != ("shaft_joint",):
            raise RuntimeError(f"Expected one shaft DOF, got {robot.joint_names}")
        if not robot.is_fixed_base:
            raise RuntimeError("Bench is not fixed-base")
        drive = robot.actuators["servo"].drive
        if type(drive).__name__ != "DriveBam":
            raise RuntimeError(f"Not native BAM: {type(drive).__name__}")
        print("PASS: native DriveBam; one fixed-base shaft per environment", flush=True)
        # Use the actual simulator tensor device and dtype for all writes.
        ex = robot.data.joint_pos.torch
        torch_device, dtype = ex.device, ex.dtype
        def tensor(x): return torch.as_tensor(x, device=torch_device, dtype=dtype)
        def as_np(x): return x.detach().cpu().numpy()
        def set_drive(name, value):
            write_group_parameter(robot.actuators, "servo", "drive", name, value)
        def get_drive(name):
            return read_group_parameter(robot.actuators, "servo", "drive", name)
        kp = tensor([float(c.meta["kp"]) for c,_ in runs]).reshape(-1,1)
        q_init = tensor(q0).reshape(-1,1)
        dq_init = tensor(dq0).reshape(-1,1)
        scene.reset()
        robot.write_joint_position_to_sim_index(position=q_init)
        robot.write_joint_velocity_to_sim_index(velocity=dq_init)
        robot.actuators.target_command.set_velocity_index(value=torch.zeros_like(q_init))
        robot.actuators.target_command.set_effort_index(value=torch.zeros_like(q_init))
        sim.forward()
        np.testing.assert_allclose(as_np(robot.data.joint_armature.torch),
                                   ARMATURE, atol=1e-6, rtol=0)
        np.testing.assert_allclose(as_np(robot.data.joint_pos.torch), q0[:,None],
                                   atol=1e-5, rtol=0)
        np.testing.assert_allclose(as_np(robot.data.joint_vel.torch), dq0[:,None],
                                   atol=1e-5, rtol=0)
        set_drive("kp_fw", kp)
        np.testing.assert_allclose(as_np(get_drive("kp_fw")), as_np(kp),atol=1e-5,rtol=0)
        vin_live = True
        vv = tensor(volts).unsqueeze(-1)
        rr = tensor(refs).unsqueeze(-1)
        try:
            set_drive("vin", vv[0])
            np.testing.assert_allclose(as_np(get_drive("vin")),volts[0,:,None],
                                       atol=1e-5,rtol=0)
        except Exception as exc:
            # Explicitly named median fallback only; do not silently change input.
            if args.voltage != "median" or not np.allclose(volts,np.median(volts)):
                raise RuntimeError("VIN live write failed. Re-run with --voltage median "
                                   "only if you accept the constant-voltage comparison.") from exc
            print("Live vin write unavailable: using authored constant median.",flush=True)
            vin_live = False
        print("PASS: Kp and voltage preparation; armature verified", flush=True)
        # GPU-resident histories avoid synchronizing the device every tick.
        n, b = refs.shape
        Q = torch.empty((n+1,b),device=torch_device,dtype=dtype)
        D = torch.empty_like(Q)
        M = torch.empty((n,b),device=torch_device,dtype=dtype)
        V = torch.empty_like(M)
        Q[0].copy_(robot.data.joint_pos.torch[:,0])
        D[0].copy_(robot.data.joint_vel.torch[:,0])
        for k in range(n):
            if vin_live and k and not np.array_equal(volts[k],volts[k-1]):
                set_drive("vin", vv[k])
            robot.actuators.target_command.set_position_index(value=rr[k])
            robot.write_data_to_sim()
            sim.step(render=False)
            scene.update(DT)
            Q[k+1].copy_(robot.data.joint_pos.torch[:,0])
            D[k+1].copy_(robot.data.joint_vel.torch[:,0])
            # Single group and one DOF per environment.
            M[k].copy_(wp.to_torch(drive.motor_torque).reshape(-1))
            V[k].copy_(wp.to_torch(drive.effective_vin).reshape(-1))
            if (k+1)%2000 == 0 or k+1 == n:
                print(f"Newton simulated {(k+1)*DT:.2f} / {n*DT:.2f} s",flush=True)
        if vin_live:
            np.testing.assert_allclose(as_np(get_drive("vin")),volts[-1,:,None],
                                       atol=1e-5,rtol=0)
        Q,D,M,V = (as_np(arr).astype(np.float64) for arr in (Q,D,M,V))
        if not all(np.isfinite(arr).all() for arr in (Q,D,M,V)):
            raise RuntimeError("Non-finite Newton trajectory")
        if np.max(np.abs(M)) >= BENCH_EFFORT_CAP-1e-4:
            raise RuntimeError("Bench effort cap became binding; cannot compare fairly")
        # Validate actual drive supply at every physics step, accounting for
        # internal drive ordering (the group-access API above checks joint order).
        np.testing.assert_allclose(np.sort(V,axis=1),np.sort(volts,axis=1),
                                   atol=2e-5,rtol=0,err_msg="Effective vin mismatch")
        print(f"PASS: native applied voltage and non-binding cap; max motor torque={np.max(np.abs(M)):.4f} Nm",
              flush=True)
    return Q,D,M,V


def write_results(out,args,runs,t,refs,volts,Q,D,M,V):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, plots = [], {}
    for j,(c,p) in enumerate(runs):
        f,m = c.f,c.meta
        ft = f["t_s"]
        qs = np.interp(ft,t,Q[:,j]); dqs = np.interp(ft,t,D[:,j])
        eq = np.rad2deg(qs-f["q_rad"]); ev = dqs-f["speed_raw"]*RAD
        mask = ft >= float(m.get("steady_start_s",0.0))
        amp = m.get("amplitude_deg")
        stat = dict(profile=p,kp=m["kp"],trajectory=m["trajectory"],group=m["group"],
                    amplitude_deg=amp,frequency_hz=m.get("frequency_hz"),
                    voltage_mode=args.voltage,median_voltage_V=float(np.median(f["voltage_V"])),
                    delay_mode=args.delay_mode,
                    applied_delay_median_ms=float(np.median(c.arrival-c.c["t_s"])*1000),
                    applied_delay_p95_ms=float(np.percentile(c.arrival-c.c["t_s"],95)*1000),
                    physics_dt_s=DT,profile_acceleration_rad_s2=c.acc if p=="accel" else None,
                    identified_max_velocity_rad_s=VMAX,identified_armature_kg_m2=ARMATURE,
                    bench_effort_cap_Nm=BENCH_EFFORT_CAP,max_motor_torque_Nm=float(np.max(np.abs(M[:,j]))),
                    rmse_angle_deg=rmse(eq),rmse_velocity_rad_s=rmse(ev),
                    max_angle_error_deg=float(np.max(np.abs(eq))),
                    steady_start_s=float(m.get("steady_start_s",0.0)),
                    steady_rmse_angle_deg=rmse(eq[mask]),steady_rmse_velocity_rad_s=rmse(ev[mask]),
                    normalized_rmse_percent=100*rmse(eq[mask])/amp if amp else None,
                    samples=len(ft))
        rows.append(stat); plots[m["kp"],m["trajectory"],p]=(c,qs,dqs)
        v_idx=np.clip(np.searchsorted(t[:-1],ft,side="right")-1,0,len(t)-2)
        np.savetxt(out/f"{c.prefix}_newton_{p}_{args.voltage}.csv",
            np.column_stack([ft,f["q_ref_rad"],f["q_rad"],qs,f["speed_raw"]*RAD,dqs,
                             f["voltage_V"],refs[v_idx,j],volts[v_idx,j]]),
            delimiter=",",comments="",header="t_s,q_ref_rad,q_real_rad,q_newton_rad,dq_real_rad_s,dq_newton_rad_s,voltage_V,internal_ref_rad,sim_voltage_V")
        print(f"{c.prefix} | {p}: q RMSE={stat['rmse_angle_deg']:.4f} deg, dq RMSE={stat['rmse_velocity_rad_s']:.4f} rad/s")
    with (out/"summary.csv").open("w",newline="",encoding="utf-8") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for group,names in (("bam",BAM_NAMES),("amplitude",AMP_NAMES)):
        for quantity in ("position","velocity"):
            fig,axes=plt.subplots(len(names),2,figsize=(12,11),sharex=True,layout="constrained")
            for i,name in enumerate(names):
                for j,kp in enumerate(KPS):
                    ax=axes[i,j]
                    keys=[(kp,name,p) for p in ("rate","accel") if (kp,name,p) in plots]
                    if not keys:
                        ax.set_visible(False);continue
                    c,_,_=plots[keys[0]]
                    f=c.f; ft=f["t_s"]
                    if quantity=="position":
                        ax.plot(ft,np.rad2deg(f["q_ref_rad"]),color="gray",ls="--",label="Command")
                        ax.plot(ft,np.rad2deg(f["q_rad"]),color="#205F98",label="Real")
                    else:
                        ax.plot(ft,f["speed_raw"]*RAD,color="#205F98",label="Real")
                    for key in keys:
                        _,q,dq=plots[key]
                        ax.plot(ft,np.rad2deg(q) if quantity=="position" else dq,
                                color="#D28643" if key[2]=="rate" else "#158C80",
                                label="Newton "+key[2],lw=1.2)
                    ax.set_title(f"{name} | Kp={kp}");ax.grid(alpha=.25)
                    ax.set_ylabel("deg" if quantity=="position" else "rad/s")
                    if i==0: ax.legend(fontsize=8)
                    if i==len(names)-1: ax.set_xlabel("Time (s)")
            fig.suptitle(f"Newton native M5 | no load | {args.voltage} voltage / {args.delay_mode} delay")
            fig.savefig(out/f"{group}_{quantity}_comparison.png",dpi=150)
            plt.close(fig)
    for p in sorted({row["profile"] for row in rows}):
        sub=[r for r in rows if r["profile"]==p]
        print(f"POOLED {p}: q={rmse([r['rmse_angle_deg'] for r in sub]):.4f} deg, "
              f"dq={rmse([r['rmse_velocity_rad_s'] for r in sub]):.4f} rad/s")
    print("Results:",out,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",default=None)
    parser.add_argument("--voltage",choices=["measured","median"],default="measured")
    parser.add_argument("--delay-mode",choices=["estimated","fixed"],default="estimated")
    parser.add_argument("--delay-ms",type=float,default=5.0)
    parser.add_argument("--profile",choices=["both","rate","accel"],default="both")
    parser.add_argument("--quick",action="store_true",help="Smoke test: only Kp32 steps")
    parser.add_argument("--dry-run",action="store_true",help="Validate dataset and firmware profiles without launching Newton")
    if "--dry-run" not in sys.argv:
        from isaaclab.app import add_launcher_args
        add_launcher_args(parser)
    args=parser.parse_args()
    if not math.isfinite(args.delay_ms) or args.delay_ms<0:
        raise ValueError("Invalid delay")
    data=ROOT/"data"
    suites=sorted(p for p in data.glob("bam_suite_*") if p.is_dir())
    suite=data/args.suite if args.suite else suites[-1] if suites else None
    if suite is None or not suite.is_dir():
        raise FileNotFoundError("Dataset directory not found")
    cases=load_cases(suite,args.delay_mode,args.delay_ms)
    if args.quick: cases=[c for c in cases if c.meta["kp"]==32 and c.meta["trajectory"]=="steps"]
    profiles=("rate","accel") if args.profile=="both" else (args.profile,)
    runs,t,refs,volts,q0,dq0=build_schedule(cases,profiles,args.voltage)
    if args.dry_run:
        print("PASS: dataset, timestamps, unloaded status and firmware profile bounds")
        return
    args.visualizer=["none"]
    tag="estimated" if args.delay_mode=="estimated" else f"fixed{args.delay_ms:g}ms"
    out=ROOT/"results"/f"{suite.name}_newton_{args.profile}_{args.voltage}_{tag}{'_quick' if args.quick else ''}"
    out.mkdir(parents=True,exist_ok=True)
    print("Dataset:",suite,"\nResults:",out,flush=True)
    Q,D,M,V=run_native(args,out,runs,t,refs,volts,q0,dq0)
    write_results(out,args,runs,t,refs,volts,Q,D,M,V)


if __name__=="__main__":
    main()