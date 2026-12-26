# Full training: python -m master_thesis.rl.train
# Smoke test:    python -m master_thesis.rl.train --num-envs 2 --iters 1
# CPU test:      add --device cpu
"""Train the V8 XY policy with the official Isaac Lab / RSL-RL runner."""

import argparse
from dataclasses import asdict
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path

import torch
from isaaclab.app import launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from .config import RLConfig
from .environment import V8RLEnv, make_direct_env_cfg
from .ppo_cfg import DEFAULT_NUM_ENVS, PPOConfig


def save_settings(run_dir, env, ppo):
    """Keep the actual run settings next to its checkpoints."""
    versions = {}
    for name in ("isaaclab", "newton", "mujoco-core", "mujoco-warp",
                 "warp-lang", "torch", "rsl-rl-lib-extras", "rsl-rl-lib"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass

    settings = {
        "num_envs": env.num_envs,
        "physics_dt": env.physics_dt,
        "control_dt": env.step_dt,
        "rl": asdict(env.rl_cfg),
        "ppo": ppo.to_dict(),
        "versions": versions,
    }
    (run_dir / "settings.json").write_text(
        json.dumps(settings, indent=2, default=str), encoding="utf-8"
    )


def main():
    ppo = PPOConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=DEFAULT_NUM_ENVS)
    parser.add_argument("--iters", type=int, default=ppo.max_iterations)
    parser.add_argument("--seed", type=int, default=ppo.seed)
    parser.add_argument("--device", default=ppo.device)
    args = parser.parse_args()

    if args.num_envs < 1 or args.iters < 1:
        parser.error("Number of environments and iterations must be positive")
    if args.num_envs * ppo.num_steps_per_env % ppo.algorithm.num_mini_batches:
        parser.error("Rollout batch size must be divisible by PPO minibatches")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is not available in the current Python environment")

    ppo.device = args.device
    ppo.seed = args.seed
    ppo.max_iterations = args.iters

    rl_cfg = RLConfig()
    env_cfg = make_direct_env_cfg(
        rl_cfg, device=args.device, num_envs=args.num_envs, seed=args.seed
    )

    repo_root = Path(__file__).resolve().parents[2]
    run_dir = (
        repo_root / "runs" / ppo.experiment_name
        / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    print(f"Training: {args.num_envs} envs, {args.iters} iterations, {args.device}")
    print(f"Rollout: {ppo.num_steps_per_env} ticks/env, seed {ppo.seed}")
    print(f"Terrain: {rl_cfg.terrain.mode}, DR: {rl_cfg.domain.enabled}, "
          f"Sensor noise: {rl_cfg.sensors.enabled}, "
          f"Home DR: {rl_cfg.domain.home_randomization_enabled}")
    print(f"Run directory: {run_dir}", flush=True)

    with launch_simulation(
        env_cfg, {"device": args.device, "visualizer": ["none"]}
    ):
        env = V8RLEnv(env_cfg, rl_cfg)
        try:
            wrapped = RslRlVecEnvWrapper(env, clip_actions=ppo.clip_actions)
            obs = wrapped.get_observations()
            if (obs["policy"].shape != (args.num_envs, rl_cfg.actor_obs_dim)
                    or obs["critic"].shape != (args.num_envs, rl_cfg.critic_obs_dim)
                    or wrapped.num_actions != rl_cfg.action_dim):
                raise RuntimeError("Unexpected RL environment dimensions")

            save_settings(run_dir, env, ppo)
            runner = OnPolicyRunner(
                wrapped, ppo.to_dict(), log_dir=str(run_dir), device=ppo.device
            )
            runner.add_git_repo_to_log(__file__)

            # Do not randomize episode lengths: the command sequence must run
            # from its actual initial standing phase, not a shifted timer.
            runner.learn(
                num_learning_iterations=ppo.max_iterations,
                init_at_random_ep_len=ppo.init_at_random_ep_len,
            )
            print(f"Training completed. Checkpoints: {run_dir}", flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
