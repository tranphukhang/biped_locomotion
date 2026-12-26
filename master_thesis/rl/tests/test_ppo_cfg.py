# Run: python -m master_thesis.rl.tests.test_ppo_cfg
"""Check the actual RSL-RL PPO API without physics or a training benchmark."""

import math
import torch
from tensordict import TensorDict
from rsl_rl.runners import OnPolicyRunner

from master_thesis.rl.config import RLConfig
from master_thesis.rl.ppo_cfg import DEFAULT_NUM_ENVS, PPOConfig


class TestVecEnv:
    """Minimal observation provider for testing agent initialization only."""

    num_envs = 4
    num_actions = 2
    max_episode_length = 750
    device = "cpu"
    cfg = {}

    def __init__(self):
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)

    def get_observations(self):
        policy = torch.randn(self.num_envs, 37)
        critic = torch.cat((policy, torch.randn(self.num_envs, 12)), dim=-1)
        return TensorDict(
            {"policy": policy, "critic": critic}, batch_size=[self.num_envs]
        )


def main():
    cfg = PPOConfig()
    env_cfg = RLConfig()

    assert DEFAULT_NUM_ENVS == 512
    assert cfg.max_iterations == 300 and cfg.num_steps_per_env == 64
    assert cfg.save_interval == 25 and cfg.seed == 42
    assert not cfg.init_at_random_ep_len
    assert cfg.obs_groups == {"actor": ["policy"], "critic": ["critic"]}
    assert cfg.clip_actions == 1.0
    assert cfg.algorithm.num_learning_epochs == 5
    assert cfg.algorithm.num_mini_batches == 16
    assert (DEFAULT_NUM_ENVS * cfg.num_steps_per_env) % cfg.algorithm.num_mini_batches == 0
    print("PASS: default 512 envs, 300 iterations, PPO hyperparameters")

    # Small synthetic batch only: instantiate the official PPO runner.
    torch.manual_seed(cfg.seed)
    env = TestVecEnv()
    cfg.device = "cpu"
    cfg.num_steps_per_env = 4
    cfg.algorithm.num_learning_epochs = 1
    cfg.algorithm.num_mini_batches = 2
    runner = OnPolicyRunner(env, cfg.to_dict(), log_dir=None, device="cpu")
    alg = runner.alg

    assert alg.actor.obs_dim == env_cfg.actor_obs_dim == 37
    assert alg.critic.obs_dim == env_cfg.critic_obs_dim == 49

    obs = env.get_observations()
    with torch.inference_mode():
        action = alg.actor(obs, stochastic_output=True)
        value = alg.critic(obs)
        assert action.shape == (env.num_envs, env_cfg.action_dim)
        assert value.shape == (env.num_envs, 1)
        torch.testing.assert_close(
            alg.actor.output_std, torch.full_like(action, 0.4)
        )

        # Changing privileged state cannot change deterministic actor output.
        changed = obs.clone()
        changed["critic"][:, 37:] += 100.0
        torch.testing.assert_close(alg.actor(obs), alg.actor(changed))
        assert torch.isfinite(action).all() and torch.isfinite(value).all()
    print("PASS: official asymmetric MLP, initial std and actor isolation")

    # Exercise the PPO update on synthetic transitions, not robot dynamics.
    with torch.inference_mode():
        for _ in range(cfg.num_steps_per_env):
            action = alg.act(obs)
            reward = 1.0 - action.clamp(-1, 1).square().mean(dim=1)
            obs = env.get_observations()
            alg.process_env_step(
                obs, reward, torch.zeros(env.num_envs, dtype=torch.long), {}
            )
        alg.compute_returns(obs)
    loss, stats = alg.update()
    assert all(math.isfinite(float(x)) for x in loss.values())
    assert all(torch.isfinite(p).all() for p in alg.actor.parameters())
    assert all(torch.isfinite(p).all() for p in alg.critic.parameters())
    print("PASS: one finite PPO update using the official RSL-RL algorithm")
    print("ALL PPO CONFIG TESTS PASSED")


if __name__ == "__main__":
    main()
