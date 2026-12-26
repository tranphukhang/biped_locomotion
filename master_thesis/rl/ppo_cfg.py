"""V8 PPO hyperparameters using the official Isaac Lab 3.1 RSL-RL API.

The robot, reward, sensors and domain randomization are configured separately
in RLConfig. The training entry point selects the number of environments.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


DEFAULT_NUM_ENVS = 512


@configclass
class PPOConfig(RslRlOnPolicyRunnerCfg):
    """V8 asymmetric actor-critic PPO."""

    seed = 42
    device = "cuda:0"
    experiment_name = "v8_bodyxy_newton"
    logger = "tensorboard"

    num_steps_per_env = 64
    max_iterations = 300
    save_interval = 25

    # Episodes start with the full stand -> three-gait -> stop sequence.
    init_at_random_ep_len = False
    compute_final_obs = False

    # Actor: 37 deployable inputs. Critic: 49 inputs including privileged state.
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=0.4,
            std_type="scalar",
        ),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 64],
        activation="elu",
        obs_normalization=True,
    )

    # PPO stores the Gaussian action and its log probability. The wrapper
    # bounds the applied environment command to the agreed [-1, 1].
    clip_actions = 1.0

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=16,
        learning_rate=3e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        optimizer="adam",
    )
