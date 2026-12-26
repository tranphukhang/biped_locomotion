# Unit test: python -m master_thesis.rl.tests.test_randomization
# Newton integration: python -m master_thesis.rl.tests.test_randomization --physics --device cpu

import argparse
import math
from dataclasses import replace

import torch
import warp as wp

from isaaclab.actuators.newton import read_group_parameter
from master_thesis.rl.config import RLConfig
from master_thesis.rl.randomization import (
    DomainRandomizer, RandomizedFirmwareProfile, sample_initial_joint_pos,
)
from master_thesis.newton_backend.firmware_profile import FirmwareProfile


def test_delay():
    cfg = RLConfig().baseline
    q = torch.zeros(3, 10)
    lag = torch.tensor([5, 10, 15])

    profile = RandomizedFirmwareProfile(cfg, q, 15)
    profile.set_command_delay(lag)
    reference = [
        FirmwareProfile(
            replace(cfg, actuator_command_delay=int(delay) * cfg.physics_dt),
            q[i:i+1],
        )
        for i, delay in enumerate(lag)
    ]

    torch.manual_seed(42)
    for _ in range(100):
        target = torch.rand_like(q)
        expected = torch.cat(
            [r.step(target[i:i+1]) for i, r in enumerate(reference)]
        )
        torch.testing.assert_close(profile.step(target), expected, rtol=0, atol=0)

    print("PASS: exact 5/10/15-tick delay versus fixed FirmwareProfile")

    old_reference = profile.reference[1:].clone()
    profile.reset(torch.zeros(1, 10), [0])
    torch.testing.assert_close(profile.reference[1:], old_reference)
    assert torch.all(profile.sent[:, 0] == -1)
    print("PASS: independent firmware delay reset")

    # Alternating packet delay must not accept an older packet after a newer one.
    profile = RandomizedFirmwareProfile(cfg, torch.zeros(1, 10), 15)
    last = -1
    for k in range(100):
        profile.set_command_delay(torch.tensor([15 if k % 2 == 0 else 0]))
        profile.step(torch.full((1, 10), float(k)))
        assert int(profile.last[0]) >= last
        last = int(profile.last[0])
    print("PASS: variable delay preserves command ordering")


def test_home():
    cfg = RLConfig()
    q_home = torch.linspace(-0.7, 0.7, 10, dtype=torch.float64).repeat(256, 1)
    original = q_home.clone()
    ideal = sample_initial_joint_pos(cfg, q_home)
    torch.testing.assert_close(ideal, original, rtol=0, atol=0)
    assert ideal.data_ptr() != q_home.data_ptr()

    cfg = replace(cfg, domain=replace(
        cfg.domain, home_randomization_enabled=True
    ))
    assert not cfg.domain.enabled
    torch.manual_seed(42)
    actual = sample_initial_joint_pos(cfg, q_home)
    count_rad = 2.0 * math.pi / cfg.sensors.encoder_counts_per_rev
    counts = (actual - q_home) / count_rad
    torch.testing.assert_close(counts, counts.round(), rtol=0, atol=1e-10)
    lo, hi = cfg.domain.home_offset_counts
    assert counts.round().min() == lo
    assert counts.round().max() == hi
    assert torch.unique(counts.round()).numel() > 1
    torch.testing.assert_close(q_home, original, rtol=0, atol=0)

    # Reset only selected environments; unselected physical states stay intact.
    selected = torch.tensor([1, 4, 9])
    before = actual.clone()
    actual[selected] = sample_initial_joint_pos(cfg, q_home[selected])
    mask = torch.ones(len(q_home), dtype=torch.bool)
    mask[selected] = False
    torch.testing.assert_close(actual[mask], before[mask], rtol=0, atol=0)
    print("PASS: ideal home, discrete encoder offsets and independent reset")


def test_physics(device):
    from master_thesis.newton_backend.environment import make_env_cfg, V8Environment

    cfg = RLConfig()
    env = V8Environment(
        cfg.baseline, make_env_cfg(cfg.baseline, device=device, num_envs=2)
    )
    robot = env.robot
    ideal = DomainRandomizer(cfg, env.sim, robot)

    ideal.reset()
    assert type(ideal.make_firmware_profile(env.home)) is FirmwareProfile
    torch.testing.assert_close(robot.data.body_mass.torch, ideal.mass0)
    torch.testing.assert_close(ideal.contact_friction(), ideal.mu0)

    print("PASS: ideal mode does not change physics")

    # Fixed values inside the proposed ranges for deterministic checks.
    dr_cfg = replace(cfg, domain=replace(
        cfg.domain,
        enabled=True,
        base_mass_scale=(1.05, 1.05),
        leg_mass_scale=(0.95, 0.95),
        base_com_offset_m=(0.001, 0.001),
        contact_friction_range=(0.62, 0.62),
        bam_friction_scale=(0.9, 0.9),
        armature_scale=(1.1, 1.1),
        actuator_voltage_range_v=(6.9, 6.9),
        actuator_delay_range_s=(0.0075, 0.0075),
    ))
    dr = DomainRandomizer(dr_cfg, env.sim, robot)
    dr.reset([1])

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)

    scale = torch.full_like(dr.mass0[1], 0.95)
    scale[dr.base_id] = 1.05

    check(robot.data.body_mass.torch[0], dr.mass0[0])
    check(robot.data.body_mass.torch[1], dr.mass0[1] * scale)
    check(robot.data.body_inertia.torch[1], dr.inertia0[1] * scale[:, None])
    check(robot.data.body_com_pos_b.torch[1, dr.base_id], dr.com0[1, dr.base_id] + 0.001)
    check(robot.data.joint_armature.torch[1], dr.armature0[1] * 1.1)

    for name, nominal in dr.actuator_nominal.items():
        vin = read_group_parameter(robot.actuators, name, "drive", "vin")
        friction = read_group_parameter(robot.actuators, name, "drive", "friction_scale")
        check(vin[0], torch.full_like(vin[0], cfg.baseline.bam_voltage))
        check(vin[1], torch.full_like(vin[1], 6.9))
        check(friction[1], nominal[1] * 0.9)

    # Repeat reset: no multiplicative drift.
    dr.reset([1])
    check(robot.data.body_mass.torch[1], dr.mass0[1] * scale)
    check(dr.contact_friction(), torch.tensor([0.8, 0.62], device=dr.device))
    assert dr.command_delay().tolist() == [10, 15]

    print("PASS: per-env mass, inertia, CoM, armature, BAM and delay reset")

    # Verify friction used by the actual MJWarp contacts after stepping.
    env.step(env.home)
    solver = env.sim.backend_manager.backend.solver
    data = solver.mjw_data
    count = int(wp.to_torch(data.nacon)[0].item())
    worlds = wp.to_torch(data.contact.worldid)[:count].long()
    friction = wp.to_torch(data.contact.friction)[:count, 0]
    assert count > 0 and worlds.unique().numel() == 2
    check(friction, dr.contact_friction()[worlds])

    print("PASS: actual Newton/MJWarp contact friction per world")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--physics", action="store_true")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    test_delay()
    test_home()
    if args.physics:
        test_physics(args.device)
    print("ALL RANDOMIZATION TESTS PASSED")


if __name__ == "__main__":
    main()
