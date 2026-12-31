# RUN FROM biped_locomotion ROOT (conda activate biped_locomotion):
# python -E actuator_validation/record_gait_sim.py
# GPU is default; explicit: --device cuda:0. CPU fallback: --device cpu
# Optional single gait: --gait forward
# Optional custom new folder: --out actuator_validation/data/my_new_run
# Default: actuator_validation/data/gait_sim_newton_50hz_YYYYMMDD_HHMMSS/
# No files are overwritten; replay_gait_servo.py finds the latest complete suite.
"""Record the existing V8 Newton baseline for actuator bench replay.

Place in biped_locomotion/actuator_validation/. Run from the repository root:
    python -E actuator_validation/record_gait_sim.py --device cuda:0

Six independent scenes and controllers are advanced together. Physics uses
the selected device; the existing baseline controller remains CPU/float64.
No actuator validation parameters or controller modules are modified.

NPZ convention: time_s[k] is the start of a control interval. q_ref_rad[k]
is the target issued at that time; q_sim_rad[k] is the observed joint position
immediately before issuing the target. q_sim_end_rad[k] is the observed state
at the end of the same 20 ms interval. All positions are radians and all
arrays use joint_names ordering. Each file contains all ten joints.
"""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "master_thesis").is_dir():
    ROOT = Path.cwd()
if not (ROOT / "master_thesis").is_dir():
    raise RuntimeError("Run from the biped_locomotion repository root.")
sys.path.insert(0, str(ROOT))

GAITS = {
    "forward": (0, 1),
    "backward": (0, -1),
    "side-left": (1, 1),
    "side-right": (1, -1),
    "yaw-left": (2, 1),
    "yaw-right": (2, -1),
}


def np_copy(tensor):
    return tensor.detach().cpu().numpy().copy()


def commit_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def read_state(env, mujoco):
    data = env.robot.data
    joint = np_copy(data.joint_pos.torch)
    velocity = np_copy(data.joint_vel.torch)
    quat = np_copy(data.root_quat_w.torch).astype(np.float64)
    rpy = np.empty((len(quat), 2), dtype=np.float64)
    tilt = np.empty(len(quat), dtype=np.float64)
    for i, q in enumerate(quat):
        flat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(flat, q[[3, 0, 1, 2]])
        r = flat.reshape(3, 3)
        rpy[i] = (np.arctan2(r[2, 1], r[2, 2]),
                  np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))
        tilt[i] = np.degrees(np.arccos(np.clip(r[2, 2], -1.0, 1.0)))
    return {
        "joint": joint, "velocity": velocity, "roll_pitch": rpy,
        "gyro": np_copy(data.root_ang_vel_b.torch),
        "root_height": np_copy(data.root_pose_w.torch)[:, 2]
                       - np_copy(env.scene.env_origins)[:, 2],
        "tilt": tilt,
    }


def bad_states(state):
    n = len(state["tilt"])
    bad = np.zeros(n, dtype=bool)
    for value in state.values():
        bad |= ~np.isfinite(value.reshape(n, -1)).all(axis=1)
    return bad | (state["root_height"] < 0.12) | (state["tilt"] > 50.0)


def run_batch(cfg, env, controller, args, mujoco):
    gaits = list(GAITS) if args.gait == "all" else [args.gait]
    n = len(gaits)
    dt = cfg.control_dt
    home = controller.home_joint_positions()
    env.reset()
    controller.reset()
    names = tuple(env.robot.joint_names)
    if names != tuple(controller.kinematics.JOINT_NAMES) or len(names) != 10:
        raise RuntimeError(f"Unexpected joint ordering: {names}")
    if not np.allclose(np_copy(home), np_copy(env.home), atol=1e-6, rtol=0):
        raise RuntimeError("Newton home and QP-IK home do not match.")
    requested = np.zeros((n, 3), dtype=np.float64)
    for i, gait in enumerate(gaits):
        axis, sign = GAITS[gait]
        speed = args.yaw_speed if axis == 2 else args.linear_speed
        requested[i, axis] = sign * speed
    nt = cfg.stand_ticks + round(args.duration / dt)
    stop_tick = round(args.stop_time / dt)
    state = read_state(env, mujoco)
    q_initial = state["joint"].copy()
    log = {key: [] for key in (
        "q_ref_rad", "q_sim_rad", "q_sim_end_rad",
        "qd_sim_rad_s", "requested_velocity", "command_velocity",
        "tilt_deg", "tilt_end_deg", "step_ticks", "dsp_ticks",
        "controller_batch_ms",
    )}
    start = time.perf_counter()
    for k in range(nt):
        bad = bad_states(state)
        if bad.any():
            raise RuntimeError(f"Invalid or fallen initial/state at tick {k}: "
                               f"{[gaits[i] for i in np.flatnonzero(bad)]}")
        if k < cfg.stand_ticks:
            target = home
            cmd = np.zeros_like(requested)
            applied_command = cmd.copy()
            step_ticks = np.full(n, cfg.default_step_ticks, dtype=np.int64)
            dsp_ticks = np.full(n, cfg.default_dsp_ticks, dtype=np.int64)
            elapsed = np.nan
        else:
            cmd = requested if args.no_stop or k - cfg.stand_ticks < stop_tick else np.zeros_like(requested)
            start_ctrl = time.perf_counter()
            out = controller.step(
                cmd, roll_pitch=state["roll_pitch"],
                angular_velocity=state["gyro"],
            )
            elapsed = (time.perf_counter() - start_ctrl) * 1000
            ok = np_copy(out["success"]).astype(bool)
            if not ok.all():
                raise RuntimeError(f"QP-IK failed at tick {k}: "
                                   f"{[gaits[i] for i in np.flatnonzero(~ok)]}")
            target = out["joint_pos_ref"]
            applied_command = np_copy(controller.command.current())
            step_ticks = np_copy(out["planner"]["phase"]["step_ticks"])
            dsp_ticks = np_copy(out["planner"]["phase"]["dsp_ticks"])
        ref = np_copy(target)
        if ref.shape != (n, 10) or not np.isfinite(ref).all():
            raise RuntimeError(f"Bad joint target at tick {k}")
        # The actual simulation state at t[k] must be sampled before the hold.
        log["q_ref_rad"].append(ref)
        log["q_sim_rad"].append(state["joint"])
        log["qd_sim_rad_s"].append(state["velocity"])
        log["requested_velocity"].append(cmd.copy())
        log["command_velocity"].append(applied_command)
        log["tilt_deg"].append(state["tilt"])
        log["step_ticks"].append(step_ticks)
        log["dsp_ticks"].append(dsp_ticks)
        log["controller_batch_ms"].append(elapsed)
        env.step(target, render=False)
        state = read_state(env, mujoco)
        bad = bad_states(state)
        if bad.any():
            raise RuntimeError(f"Invalid or fallen state after tick {k}: "
                               f"{[gaits[i] for i in np.flatnonzero(bad)]}")
        log["q_sim_end_rad"].append(state["joint"])
        log["tilt_end_deg"].append(state["tilt"])
        if (k + 1) % 50 == 0 or k + 1 == nt:
            print(f"{k+1}/{nt} ticks | {n} parallel envs | {time.perf_counter()-start:.1f}s wall", flush=True)
    arrays = {key: np.asarray(value) for key, value in log.items()}
    t = np.arange(nt, dtype=np.float64) * dt
    # Prove data ordering and state continuity, rather than shifting either trace.
    assert np.array_equal(arrays["q_sim_rad"][1:], arrays["q_sim_end_rad"][:-1])
    kp = np.array([cfg.bam_kp_ankle if name.endswith("_ankle") else cfg.bam_kp_main
                   for name in names], dtype=np.float64)
    commit = commit_hash()
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for i, gait in enumerate(gaits):
        record = {key: (value if key == "controller_batch_ms" else value[:, i])
                  for key, value in arrays.items()}
        record.update(
            time_s=t, time_end_s=t+dt, joint_names=np.asarray(names),
            q_initial_rad=q_initial[i], expected_kp=kp,
            control_hz=cfg.control_hz, control_dt_s=dt,
            physics_hz=cfg.physics_hz,
            gait=gait, reason="completed", schema_version=1,
            source_commit=commit, standing_time_s=cfg.stand_ticks*dt,
            stop_time_s=np.nan if args.no_stop else (cfg.stand_ticks+stop_tick)*dt,
            sim_voltage_v=cfg.bam_voltage,
            mpc_prediction_steps=cfg.lipm_prediction_steps,
            gait_profile=np.asarray(cfg.gait_profiles[list(GAITS).index(gait)], dtype=float),
        )
        path = output / (gait + ".npz")
        np.savez_compressed(path, **record)
        p = record["q_ref_rad"]
        q = record["q_sim_rad"]
        summaries.append({
            "gait": gait, "file": path.name, "samples": nt,
            "max_tilt_deg": float(record["tilt_end_deg"].max()),
            "joint_names": list(names),
            "command_excursion_deg": np.rad2deg(np.ptp(p, axis=0)).tolist(),
            "command_peak_speed_rad_s": np.max(np.abs(np.diff(p, axis=0))/dt, axis=0).tolist(),
            "sim_vs_command_rmse_deg": np.rad2deg(np.sqrt(np.mean((p-q)**2, axis=0))).tolist(),
        })
        print(f"Saved {path} ({nt} samples x {len(names)} joints)")
    (output / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "source_commit": commit, "device": str(env.home.device),
        "created_at": datetime.now().astimezone().isoformat(),
        "control_hz": cfg.control_hz,
        "timestamp_convention": "start of interval; q_sim sampled before q_ref issued",
        "simulation_only": True, "runs": summaries,
    }, indent=2), encoding="utf-8")
    print(f"PASS: {n}/{n} completed, {nt} samples per gait, data at {output.resolve()}")


def main():
    import mujoco
    from isaaclab.app import add_launcher_args, launch_simulation
    from master_thesis.baseline.config import BaselineConfig, DEFAULT_SCENE_XML
    from master_thesis.baseline.controller import BaselineController
    from master_thesis.newton_backend.environment import V8Environment, make_env_cfg

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gait", choices=["all", *GAITS], default="all")
    parser.add_argument("--linear-speed", type=float, default=0.04)
    parser.add_argument("--yaw-speed", type=float, default=0.6)
    parser.add_argument("--duration", type=float, default=8.0,
                        help="Seconds after initial standing")
    parser.add_argument("--stop-time", type=float, default=4.12,
                        help="Seconds after initial standing when velocity command becomes zero")
    parser.add_argument("--no-stop", action="store_true")
    parser.add_argument("--out", type=Path, default=None,
                        help="New output directory; never overwritten")
    parser.add_argument("--ground-usd", type=Path, default=None,
                        help="Optional local cached USD ground asset for offline test")
    add_launcher_args(parser)
    args = parser.parse_args()
    vals = [args.linear_speed, args.yaw_speed, args.duration, args.stop_time]
    if not np.isfinite(vals).all() or min(vals[:3]) <= 0:
        parser.error("Speeds and duration must be finite and positive")
    if not args.no_stop and not 0 <= args.stop_time < args.duration:
        parser.error("stop-time must be within duration")
    if args.out is None:
        args.out = ROOT / "actuator_validation" / "data" / (
            "gait_sim_newton_50hz_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    args.out = args.out.resolve()
    if args.out.exists():
        parser.error(f"Output exists: {args.out}")
    args.visualizer = ["none"]
    cfg = BaselineConfig()
    if cfg.control_hz != 50:
        raise RuntimeError("Replay dataset requires baseline control_hz=50.")
    if round(args.duration/cfg.control_dt) < 2:
        parser.error("Duration too short")
    if not cfg.use_directional_gait_profiles or len(cfg.gait_profiles) != 6:
        raise RuntimeError("Current directional-profile baseline is required.")
    n = len(GAITS) if args.gait == "all" else 1
    device = args.device or "cuda:0"
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu for a CPU run.")
    env_cfg = make_env_cfg(cfg, device=device, num_envs=n)
    if args.ground_usd:
        if not args.ground_usd.is_file():
            parser.error("Local ground USD not found")
        env_cfg.scene.ground.spawn.usd_path = str(args.ground_usd.resolve())
        env_cfg.scene.ground.spawn.color = None
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
    controller = BaselineController(cfg, model, num_envs=n)
    print(f"Newton {device}: {n} independent environments, controller {cfg.device}.", flush=True)
    with launch_simulation(env_cfg, args):
        env = V8Environment(cfg, env_cfg)
        run_batch(cfg, env, controller, args, mujoco)


if __name__ == "__main__":
    main()