# Ideal: python -m master_thesis.rl.tests.test_environment --device cuda:0
# Optional home: add --home-randomization
"""Integration checks using the real Isaac Lab 3.1 / Newton simulation."""

import argparse
from dataclasses import replace
import math

import torch
import warp as wp
from isaaclab.app import launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from master_thesis.rl.config import RLConfig
from master_thesis.rl.environment import V8RLEnv, make_direct_env_cfg


def check_obs(obs, env):
    assert obs["policy"].shape == (env.num_envs, 37)
    assert obs["critic"].shape == (env.num_envs, 49)
    for value in obs.values():
        assert value.dtype == torch.float32 and torch.isfinite(value).all()
    torch.testing.assert_close(obs["critic"][:, :37], obs["policy"])


def test_environment(env, cfg):
    # Wrapper calls reset again, which must safely replace the prepared tick.
    obs, _ = env.reset()
    check_obs(obs, env)
    wrapper = RslRlVecEnvWrapper(env, clip_actions=1.0)
    obs = wrapper.get_observations()
    check_obs(obs, env)

    q = env.robot.data.joint_pos.torch.clone()
    torch.testing.assert_close(obs["policy"][:, 9:19], q)
    if cfg.domain.home_randomization_enabled:
        counts = (q - env.home) * cfg.sensors.encoder_counts_per_rev / (2 * math.pi)
        torch.testing.assert_close(counts, counts.round(), rtol=0, atol=1e-4)
        assert counts.abs().max() <= 32.001 and counts.abs().max() > 0
    else:
        torch.testing.assert_close(q, env.home, rtol=0, atol=1e-7)
        expected = env.controller.home["feet_pos"].expand(env.num_envs, -1, -1)
        actual = env._feet() - env.scene.env_origins[:, None, :]
        torch.testing.assert_close(actual.to(expected), expected, rtol=0, atol=2e-6)

    assert wrapper.num_actions == 2 and wrapper.max_episode_length == 750
    assert env.step_dt == 0.02 and env.physics_dt == 0.0005
    print("PASS: DirectRLEnv and RSL-RL 37/49 observation layout, home and timing")

    action = torch.ones((2, 2), device=env.device)
    time = wp.to_torch(env.sim.backend_manager.backend.solver.mjw_data.time)
    start = time.clone()
    for k in range(cfg.baseline.stand_ticks):
        obs, reward, done, _ = wrapper.step(action)
        check_obs(obs, env)
        assert not done.any()
        assert torch.all(reward == 0)
        assert env.rewards.samples == 40
        assert env._sim_step_counter == (k+1)*40
        torch.testing.assert_close(
            time - start, torch.full_like(time, (k+1)*0.02), rtol=0, atol=1e-5
        )
        assert env.controller.tick.tolist() == [k+1, k+1]
        torch.testing.assert_close(env._joint_target, env.home)
        assert torch.all(env.previous_action == 0)
    assert env.contacts.active().all()
    assert (env._normal_forces() > 1.0).all()
    print("PASS: exact firmware/contact ticks, nominal warmup and active sole contacts")

    # Actual control after initial stand; use modest action for integration.
    action.fill_(0.1)
    obs, reward, done, _ = wrapper.step(action)
    check_obs(obs, env)
    assert not done.any() and torch.isfinite(reward).all()
    assert (reward > 0).all()
    torch.testing.assert_close(env.previous_action, action.to(env.previous_action))
    print("PASS: actor action, QP-IK, Newton dynamics and nonzero reward")

    # Force a time limit for env 0 only, without running another 729 ticks.
    env.episode_length_buf[0] = cfg.episode_ticks - 1
    obs, reward, done, extras = wrapper.step(action)
    check_obs(obs, env)
    assert done.tolist() == [1, 0]
    assert extras["time_outs"].tolist() == [True, False]
    assert not env.reset_terminated.any()
    assert env.controller.tick.tolist() == [0, 22]
    assert env.command.tick.tolist() == [0, 22]
    assert env.episode_length_buf.tolist() == [0, 22]
    assert torch.all(env.previous_action[0] == 0)
    assert torch.isfinite(reward).all() and reward[0] > -1
    print("PASS: timeout has no fall penalty; independent autoreset")

    # Deliberately exceed the 60-degree fall criterion in env 1 only.
    # Lift the body clear of the floor first to avoid a large penetration.
    ids = torch.tensor([1], device=env.device)
    pose = env.robot.data.root_pose_w.torch[ids].clone()
    pose[:, 2] += 0.1
    angle = math.radians(80) / 2
    pose[:, 3:] = pose.new_tensor([math.sin(angle), 0, 0, math.cos(angle)])
    env.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    env.robot.write_root_velocity_to_sim_index(
        root_velocity=pose.new_zeros((1, 6)), env_ids=ids
    )
    env.sim.forward()
    obs, reward, done, extras = wrapper.step(action)
    check_obs(obs, env)
    assert done.tolist() == [0, 1]
    assert env.reset_terminated.tolist() == [False, True]
    assert not extras["time_outs"].any()
    assert reward[1] < -2.8
    assert env.controller.tick.tolist() == [1, 0]
    assert env.command.tick.tolist() == [1, 0]
    assert torch.all(env.previous_action[1] == 0)
    print("PASS: substep fall, single penalty and independent recovery")

    # New episode starts with a valid observation and no repeated fall penalty.
    obs, reward, done, _ = wrapper.step(torch.zeros_like(action))
    check_obs(obs, env)
    assert not done.any() and torch.all(reward == 0)
    print("PASS: normal step immediately after autoreset")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--home-randomization", action="store_true")
    args = parser.parse_args()

    cfg = RLConfig()
    if args.home_randomization:
        cfg = replace(cfg, domain=replace(cfg.domain, home_randomization_enabled=True))
    env_cfg = make_direct_env_cfg(cfg, device=args.device, num_envs=2)
    with launch_simulation(env_cfg, {"device": args.device, "visualizer": ["none"]}):
        env = V8RLEnv(env_cfg, cfg)
        try:
            test_environment(env, cfg)
        finally:
            env.close()
    print("ALL RL ENVIRONMENT TESTS PASSED")


if __name__ == "__main__":
    main()
