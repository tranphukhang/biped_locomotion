# Newton viewer:
# python -m master_thesis.newton_backend.run --gait forward --viz newton
# All six gaits, GPU physics (controller remains CPU):
# python -m master_thesis.newton_backend.run --gait all --headless --no-plot
# CPU physics: add --device cpu
"""Run the unchanged V8 baseline controller on Newton/MJWarp."""
import argparse
from pathlib import Path
import time

import mujoco
import numpy as np
from isaaclab.app import add_launcher_args, launch_simulation

from ..baseline.config import BaselineConfig, DEFAULT_SCENE_XML
from ..baseline.controller import BaselineController
from .environment import V8Environment, make_env_cfg


GAITS = {
    'forward':    (0,  1),
    'backward':   (0, -1),
    'side-left':  (1,  1),
    'side-right': (1, -1),
    'yaw-left':   (2,  1),
    'yaw-right':  (2, -1),
}


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def measure(env, nominal_yaw):
    """Read Newton state; compare in the same nominal heading frame."""
    data = env.robot.data
    com, v = env.com()
    com, v = array(com[0]), array(v[0])
    q = array(data.root_quat_w.torch[0]).astype(np.float64)
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, q[[3, 0, 1, 2]])
    R = R.reshape(3, 3)
    rp = np.array([np.arctan2(R[2, 1], R[2, 2]),
                   np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))])
    gyro = array(data.root_ang_vel_b.torch[0])
    omega_w = array(data.root_ang_vel_w.torch[0])
    c, s = np.cos(nominal_yaw), np.sin(nominal_yaw)
    velocity = np.array([c*v[0] + s*v[1], -s*v[0] + c*v[1], omega_w[2]])
    tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
    root = array(data.root_pose_w.torch[0])
    joints = array(data.joint_pos.torch[0])
    joint_vel = array(data.joint_vel.torch[0])
    forces = array(env.foot_normal_forces()[0])
    return com, velocity, tilt, rp, gyro, forces, root, joints, joint_vel


def run_gait(cfg, env, model, gait, speed, duration, stop_time, render):
    controller = BaselineController(cfg, model, num_envs=1)
    env.reset()
    axis, sign = GAITS[gait]
    command = np.zeros(3)
    command[axis] = sign * speed
    home = controller.home_joint_positions()
    standing_time = cfg.stand_ticks * cfg.control_dt
    total_ticks = round(duration / cfg.control_dt)
    stop_tick = None if stop_time is None else round(stop_time / cfg.control_dt)
    h = {key: [] for key in (
        'time', 'command', 'velocity', 'com', 'tilt', 'forces',
        'controller_ms', 'roll_pitch', 'roll_pitch_ref', 'angular_velocity',
        'root_pose_xyzw', 'joint_pos', 'joint_vel', 'joint_target', 'joint_effort',
    )}
    state = measure(env, 0.0)
    reason = 'completed'

    def record(vref, yaw, elapsed_ms, rp_ref, q_ref):
        nonlocal state
        state = measure(env, yaw)
        com, vel, tilt, rp, gyro, forces, root, joints, joint_vel = state
        values = (
            (len(h['time']) + 1) * cfg.control_dt, vref.copy(), vel, com,
            tilt, forces, elapsed_ms, rp, rp_ref.copy(), gyro, root, joints,
            joint_vel, array(q_ref[0]), array(env.robot.actuators.applied_effort.torch[0]),
        )
        for key, value in zip(h, values):
            h[key].append(value)
        if not all(np.isfinite(v).all() for v in state):
            return 'non-finite simulation state'
        if root[2] < 0.12 or tilt > 50.0:
            return 'fell'
        if render and not env.sim.is_running():
            return 'viewer closed'
        return None

    print(f'\nRUN {gait}: speed={speed:g}; stand={standing_time:g}s; duration={duration:g}s', flush=True)
    for _ in range(cfg.stand_ticks):
        env.step(home, render=render)
        problem = record(np.zeros(3), 0.0, np.nan, np.zeros(2), home)
        if problem:
            reason = problem + ' during initial standing'
            break

    if reason == 'completed':
        for k in range(total_ticks):
            target = command if stop_tick is None or k < stop_tick else np.zeros(3)
            t0 = time.perf_counter()
            out = controller.step(
                target[None, :], roll_pitch=state[3][None, :],
                angular_velocity=state[4][None, :])
            elapsed = (time.perf_counter() - t0) * 1000
            if not bool(out['success'][0]):
                reason = f'QP-IK failed at tick {k}'
                break
            env.step(out['joint_pos_ref'], render=render)
            problem = record(array(controller.command.current()[0]),
                             float(controller.world_yaw()[0]), elapsed,
                             array(out['roll_pitch_ref'][0]), out['joint_pos_ref'])
            if problem:
                reason = f'{problem} at gait time {k*cfg.control_dt:.2f}s'
                break

    h = {key: np.asarray(value) for key, value in h.items()}
    h.update(gait=gait, speed=speed, reason=reason, standing_time=standing_time,
             stop_time=None if stop_time is None else standing_time + stop_time)
    print_summary(h)
    return h


def print_summary(h):
    print('Result:', h['reason'])
    if not len(h['time']):
        return
    axis, sign = GAITS[h['gait']]
    steady = sign*h['command'][:, axis] >= 0.95*h['speed']
    if steady.any():
        actual = sign*h['velocity'][steady, axis]
        ref = sign*h['command'][steady, axis]
        unit = 'rad/s' if axis == 2 else 'm/s'
        print(f'Steady mean velocity: {actual.mean():.5f} {unit}')
        print(f'Steady instantaneous RMSE: {np.sqrt(np.mean((actual-ref)**2)):.5f} {unit}')
    print(f'Max body tilt: {h["tilt"].max():.3f} deg')
    print(f'Max attitude reference norm: {np.degrees(np.linalg.norm(h["roll_pitch_ref"],axis=1).max()):.3f} deg')
    if h['stop_time'] is not None and h['reason'] == 'completed':
        final = h['time'] >= h['time'][-1] - 1.0
        p = h['com'][final,:2]
        print(f'Final 1 s both feet loaded: {(h["forces"][final]>1).all(axis=1).mean()*100:.1f}%')
        print(f'Final 1 s CoM XY drift: {np.linalg.norm(p[-1]-p[0])*1000:.3f} mm')
    ms = h['controller_ms'][np.isfinite(h['controller_ms'])]
    if len(ms):
        print(f'Controller mean: {ms.mean():.3f} ms; P99: {np.percentile(ms,99):.3f} ms', flush=True)


def plot_gait(h):
    import matplotlib.pyplot as plt
    t = h['time']
    if not len(t):
        return
    fig, axs = plt.subplots(3, 2, figsize=(14, 9), sharex=True, layout='constrained')
    for i, ax in enumerate((axs[0,0], axs[0,1], axs[1,0])):
        scale = 1000 if i < 2 else 1
        ax.plot(t, h['command'][:,i]*scale, 'r--', label='Reference')
        ax.plot(t, h['velocity'][:,i]*scale, color='tab:blue', label='Measured')
        ax.set_ylabel(('Vx [mm/s]', 'Vy [mm/s]', 'Yaw rate [rad/s]')[i])
        ax.legend()
    axs[1,1].plot(t,h['tilt'],color='tab:purple')
    axs[1,1].set_ylabel('Body tilt [deg]')
    axs[2,0].plot(t,h['forces'][:,0],label='Left foot')
    axs[2,0].plot(t,h['forces'][:,1],label='Right foot')
    axs[2,0].legend()
    axs[2,0].set_ylabel('Normal force [N]')
    axs[2,1].plot(t,h['controller_ms'])
    axs[2,1].axhline(20,color='r',linestyle='--')
    axs[2,1].set_ylabel('Controller time [ms]')
    for ax in axs.flat:
        ax.grid(alpha=0.3)
        if h['stop_time'] is not None:
            ax.axvline(h['stop_time'],color='k',linestyle=':',alpha=0.6)
    for ax in axs[-1,:]:
        ax.set_xlabel('Simulation time [s]')
    fig.suptitle(f'V8 Newton: {h["gait"]} ({h["reason"]})')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gait', choices=['all', *GAITS], default='forward')
    parser.add_argument('--speed', type=float)
    parser.add_argument('--duration', type=float, default=8.0)
    parser.add_argument('--stop-time', type=float, default=4.12)
    parser.add_argument('--no-stop', action='store_true')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--out', type=Path, default=None)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.duration <= 0 or (args.speed is not None and args.speed <= 0):
        parser.error('Duration and speed must be positive')
    if not args.no_stop and not 0 <= args.stop_time < args.duration:
        parser.error('Stop time must be within gait duration')
    if args.gait == 'all' and args.speed is not None:
        parser.error('Custom speed requires a single gait')
    if args.headless:
        args.visualizer = ['none']
    render = bool(args.visualizer and args.visualizer != ['none'])

    # The baseline controller stays CPU/float64. Newton can run CPU or GPU.
    cfg = BaselineConfig()
    env_cfg = make_env_cfg(cfg, args.device or 'cuda:0')
    if args.visualizer == ['newton']:
        from isaaclab.visualizers import VisualizerCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        env_cfg.sim.visualizer_cfgs = VisualizerCfg(
            backend=NewtonGLBackendCfg(show_contacts=True)
        )
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
    histories = []
    with launch_simulation(env_cfg, args):
        env = V8Environment(cfg, env_cfg)
        if render:
            env.sim.set_camera_view(eye=(0.8,-1.0,0.6), target=(0,0,0.18))
        for gait in (list(GAITS) if args.gait == 'all' else [args.gait]):
            speed = args.speed if args.speed is not None else (0.6 if GAITS[gait][0]==2 else 0.04)
            h = run_gait(cfg, env, model, gait, speed, args.duration,
                         None if args.no_stop else args.stop_time, render)
            histories.append(h)
            if args.out:
                args.out.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(args.out / f'{gait}.npz',
                    **{k: (np.nan if v is None else v) for k,v in h.items()})
            if render and not env.sim.is_running():
                break
    if not args.no_plot:
        import matplotlib.pyplot as plt
        for h in histories:
            plot_gait(h)
        plt.show()


if __name__ == '__main__':
    main()