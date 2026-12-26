# Viewer:   python -m master_thesis.rl.play --checkpoint path/to/model_299.pt
# Headless: add --headless; suppress plots with --no-plot
"""Play one V8 PPO episode using deterministic RSL-RL inference."""

import argparse
import math
from pathlib import Path
import time

import numpy as np
import torch
from isaaclab.app import launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from ..baseline.rotation_utils import quat_to_matrix
from .command import GaitCommand
from .config import RLConfig
from .environment import V8RLEnv, make_direct_env_cfg
from .ppo_cfg import PPOConfig


class PlayEnv(V8RLEnv):
    """Collect playback data before DirectRLEnv autoresets the robot."""

    def __init__(self, env_cfg, rl_cfg, record_plot=True):
        self.record_plot = record_plot
        self.history = []
        self.actor_ms = 0.0
        self.obs_ms = 0.0
        self.control_ms = 0.0
        super().__init__(env_cfg, rl_cfg)

    def _get_observations(self):
        start = time.perf_counter()
        cached = self._obs_cache is not None
        obs = super()._get_observations()
        if self.record_plot and not cached:
            self.obs_ms = (time.perf_counter() - start) * 1000.0
        return obs

    def _pre_physics_step(self, actions):
        if self.record_plot:
            self.plot_command = self._plan["velocity_command"][0].clone()
        start = time.perf_counter()
        super()._pre_physics_step(actions)
        if self.record_plot:
            self.control_ms = self.obs_ms + self.actor_ms + (
                time.perf_counter() - start
            ) * 1000.0

    def _get_dones(self):
        result = super()._get_dones()
        if self.record_plot:
            # State is still the actual final state of this control tick.
            # DirectRLEnv performs the reset only after _get_dones returns.
            _, velocity = self._com(velocity=True)
            vx, vy = velocity[0, :2].tolist()
            yaw = float(self.controller.world_yaw()[0])
            c, s = math.cos(yaw), math.sin(yaw)
            wz = float(self.robot.data.root_ang_vel_w.torch[0, 2])
            actual = (c * vx + s * vy, -s * vx + c * vy, wz)

            q = self.robot.data.root_quat_w.torch[0]
            R = quat_to_matrix(q[[3, 0, 1, 2]])
            tilt = math.degrees(math.acos(float(R[2, 2].clamp(-1, 1))))

            self.history.append((
                float(self.episode_length_buf[0]) * self.step_dt,
                self.plot_command.tolist(), actual, tilt, self.control_ms,
            ))
        return result


def plot_history(history, reason):
    """Same tracking-plot layout and colors as the Newton baseline."""
    if not history:
        return

    import matplotlib.pyplot as plt

    t, command, velocity, tilt, control_ms = (
        np.asarray(values) for values in zip(*history)
    )
    fig, axs = plt.subplot_mosaic(
        [["vx", "vy"], ["yaw", "tilt"], ["control", "control"]],
        figsize=(14, 9), layout="constrained"
    )

    for i, ax in enumerate((axs["vx"], axs["vy"], axs["yaw"])):
        scale = 1000.0 if i < 2 else 1.0
        ax.plot(t, command[:, i] * scale, "r--", label="Reference")
        ax.plot(t, velocity[:, i] * scale, color="tab:blue", label="Measured")
        ax.set_ylabel(("Vx [mm/s]", "Vy [mm/s]", "Yaw rate [rad/s]")[i])
        ax.legend()

    axs["tilt"].plot(t, tilt, color="tab:purple")
    axs["tilt"].set_ylabel("Body tilt [deg]")

    axs["control"].plot(t, control_ms)
    axs["control"].axhline(20.0, color="r", linestyle=":")
    axs["control"].set_ylabel("Obs + policy + control [ms]")

    for ax in axs.values():
        ax.grid(alpha=0.3)
        ax.set_xlabel("Simulation time [s]")

    fig.suptitle(f"V8 PPO / Newton ({reason})")
    plt.show()


@torch.inference_mode()
def play_episode(env, wrapped, policy, headless):
    obs = wrapped.get_observations()
    gait_ids = env.command.gait_ids[0].tolist()
    commands = env.command.commands[0].cpu().tolist()
    names = [GaitCommand.GAITS[i] for i in gait_ids]
    walk_ticks = [0] * len(names)

    print("\nPlanned episode:")
    for name, (vx, vy, wz) in zip(names, commands):
        print(f"  {name:10s}: vx={vx:+.4f}, vy={vy:+.4f}, yaw={wz:+.4f}")

    if not headless:
        env.sim.set_camera_view(eye=(0.8, -1.0, 0.6), target=(0, 0, 0.18))

    reward_sum = 0.0
    elapsed_ticks = 0
    reason = "episode timeout"
    previous_gait = -1

    for _ in range(env.rl_cfg.episode_ticks):
        if not headless and not env.sim.is_running():
            reason = "viewer closed"
            break

        start = time.perf_counter()
        phase = int(env.command.phase[0])
        gait = int(env.command.gait_index[0])
        if phase == GaitCommand.WALK:
            if gait != previous_gait:
                print(f"Walking: {names[gait]}", flush=True)
                previous_gait = gait
            walk_ticks[gait] += 1

        # The official MLP returns its deterministic mean by default.
        # The same wrapper clips actions to [-1, 1] as in training.
        actor_start = time.perf_counter()
        action = policy(obs)
        env.actor_ms = (time.perf_counter() - actor_start) * 1000.0
        if action.shape != (1, env.rl_cfg.action_dim) or not torch.isfinite(action).all():
            raise RuntimeError("Invalid actor output")

        obs, reward, done, _ = wrapped.step(action)
        if not torch.isfinite(reward).all():
            raise RuntimeError("Non-finite reward during playback")

        reward_sum += float(reward[0])
        elapsed_ticks += 1

        # DirectRLEnv resets terminated envs in the same step. Stop here
        # instead of accidentally displaying the next episode as this one.
        if bool(done[0]):
            if bool(env.reset_terminated[0]):
                reason = ("QP-IK failed" if not bool(env._qp_success[0])
                          else "body tilt exceeded limit")
            else:
                reason = "episode timeout"
            break

        if not headless:
            # Real-time pacing only when simulation is faster than real time.
            time.sleep(max(0.0, env.step_dt - (time.perf_counter() - start)))

    print(f"\nResult: {reason}")
    print(f"Simulated duration: {elapsed_ticks * env.step_dt:.2f} s")
    print(f"Episode reward: {reward_sum:.4f}")
    for name, ticks in zip(names, walk_ticks):
        print(f"  {name:10s}: {ticks * env.step_dt:.2f} s commanded walking")
    print("PLAYBACK FINISHED", flush=True)
    return reason


def main():
    ppo = PPOConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=ppo.seed)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    ppo.device = "cpu"
    ppo.seed = args.seed
    rl_cfg = RLConfig()
    env_cfg = make_direct_env_cfg(
        rl_cfg, device=ppo.device, num_envs=1, seed=args.seed
    )

    visualizer = ["none"] if args.headless else ["newton"]
    if not args.headless:
        from isaaclab.visualizers import VisualizerCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        env_cfg.sim.visualizer_cfgs = VisualizerCfg(
            backend=NewtonGLBackendCfg(show_contacts=True)
        )

    with launch_simulation(
        env_cfg, {"device": ppo.device, "visualizer": visualizer}
    ):
        env = PlayEnv(env_cfg, rl_cfg, record_plot=not args.no_plot)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions)
            runner = OnPolicyRunner(
                wrapped, ppo.to_dict(), log_dir=None, device=ppo.device
            )
            runner.load(str(checkpoint), map_location=ppo.device)
            policy = runner.get_inference_policy(device=ppo.device)
            print(f"Loaded checkpoint: {checkpoint}", flush=True)
            reason = play_episode(env, wrapped, policy, args.headless)
        finally:
            env.close()

    if not args.no_plot:
        plot_history(env.history, reason)


if __name__ == "__main__":
    main()
