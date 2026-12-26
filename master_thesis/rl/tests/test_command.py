"""Run: python -m master_thesis.rl.tests.test_command"""

import torch

from master_thesis.baseline.velocity_command import VelocityCommand
from master_thesis.baseline.planner.contact_scheduler import ContactScheduler
from master_thesis.rl.config import RLConfig
from master_thesis.rl.command import GaitCommand


def main():
    torch.manual_seed(42)
    cfg = RLConfig()
    n = 64

    gen = GaitCommand(cfg, n)
    vel = VelocityCommand(cfg.baseline, n)
    scheduler = ContactScheduler(cfg.baseline, n)

    modes = gen.gait_ids.sort(dim=1).values
    assert torch.all(modes[:, 1:] != modes[:, :-1])
    assert torch.all((gen.commands != 0).sum(dim=-1) == 1)

    for axis, bounds in enumerate(
        (cfg.vx_range, cfg.vy_range, cfg.wz_range)
    ):
        assert torch.all(gen.commands[..., axis] >= bounds[0])
        assert torch.all(gen.commands[..., axis] <= bounds[1])

    print("PASS: three distinct pure-axis gaits and command bounds")

    counts = torch.zeros((n, cfg.gait_count), dtype=torch.long)
    starts = []

    for k in range(cfg.episode_ticks):
        _, stopped = vel.stop_signals()
        ready = (scheduler.mode == ContactScheduler.STAND) & stopped

        old_phase = gen.phase.clone()
        cmd = gen.target(ready)
        torch.testing.assert_close(gen.target(ready), cmd)

        walking = (cmd != 0).any(dim=1)
        new_gait = walking & (old_phase != gen.WALK)

        assert torch.all(ready[new_gait])

        if new_gait.any():
            assert new_gait.all()
            starts.append(k)

        assert torch.all((cmd != 0).sum(dim=1) <= 1)

        vel.set_target(cmd)
        current = vel.current()

        assert torch.all((current != 0).sum(dim=1) <= 1)

        stop_requested, stopped = vel.stop_signals()
        scheduler.update(cmd, stop_requested, stopped)

        counts[gen._rows, gen.gait_index] += walking.to(torch.long)

        vel.advance()
        scheduler.advance()
        gen.advance()

    assert starts == [20, 260, 500]
    assert torch.all(counts == cfg.gait_ticks)
    assert torch.all(gen.tick == cfg.episode_ticks)
    assert torch.all(scheduler.mode == scheduler.STAND)
    assert torch.all(vel.current() == 0)

    print("PASS: 750 ticks, all three gaits and full stopping")
    print("PASS: no mixed velocity axes during ramp")

    # A transition may not start the next gait before STAND.
    gen.reset()
    gen.phase[:] = gen.TRANSITION
    gen.phase_tick[:] = cfg.transition_ticks
    ready = torch.ones(n, dtype=torch.bool)
    ready[0] = False

    cmd = gen.target(ready)
    assert torch.all(cmd[0] == 0)
    assert gen.gait_index[0] == 0
    assert torch.all(gen.gait_index[1:] == 1)

    ready[0] = True
    gen.target(ready)
    assert gen.gait_index[0] == 1

    print("PASS: transition waits for STAND independently")

    # Partial resets must not change other environments.
    old_commands = gen.commands.clone()
    old_ids = gen.gait_ids.clone()
    old_tick = gen.tick.clone()
    old_phase = gen.phase.clone()
    old_index = gen.gait_index.clone()

    gen.reset([0])

    assert gen.tick[0] == 0
    assert gen.phase[0] == gen.INITIAL_STAND
    assert gen.gait_index[0] == 0

    for actual, expected in (
        (gen.commands, old_commands),
        (gen.gait_ids, old_ids),
        (gen.tick, old_tick),
        (gen.phase, old_phase),
        (gen.gait_index, old_index),
    ):
        torch.testing.assert_close(actual[1:], expected[1:])

    print("PASS: independent environment reset")
    print("ALL COMMAND TESTS PASSED")


if __name__ == "__main__":
    main()