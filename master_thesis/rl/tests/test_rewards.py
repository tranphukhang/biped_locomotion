# Run: python -m master_thesis.rl.tests.test_rewards

from dataclasses import replace
import math
import torch

from master_thesis.rl.config import RLConfig
from master_thesis.rl.rewards import RewardModel
from master_thesis.baseline.planner.contact_scheduler import ContactScheduler


def main():
    cfg = RLConfig()
    d = cfg.baseline.dtype

    def tensor(x):
        return torch.tensor(x, dtype=d)

    n = 2
    model = RewardModel(cfg, n)
    quat = tensor([[0, 0, 0, 1]] * n)
    com = tensor([[0, 0, 0.18]] * n)
    feet = tensor([[[0, 0.06, 0], [0, -0.06, 0]]] * n)
    zero_action = torch.zeros(n, 2, dtype=d)
    both = torch.ones(n, 2, dtype=torch.bool)
    success = torch.ones(n, dtype=torch.bool)

    def run_tick(
        k, *, step_ticks=10, local_tick=0, walking=False,
        swing=False, xy_error=0.0, action=None, previous=None,
        feet_delta=0.0, low_height=False, tilt_once=False, qp_success=success,
    ):
        contact = both.clone()
        if swing:
            contact[:, 0] = False

        plan = {
            "tick": torch.full((n,), k),
            "phase": {
                "mode": torch.full(
                    (n,), ContactScheduler.WALK if walking else ContactScheduler.STAND
                ),
                "step_ticks": torch.full((n,), step_ticks),
                "local_tick": torch.full((n,), local_tick),
                "contact": contact,
                "ssp": torch.full((n,), swing),
                "swing": torch.full((n,), 0 if walking else -1),
            },
            "frame_origin_world": torch.zeros(n, 2, dtype=d),
            "frame_yaw_world": torch.zeros(n, dtype=d),
            "center_xy": torch.zeros(n, 2, dtype=d),
            "center_xy_ref": torch.zeros(n, 2, dtype=d),
            "yaw": torch.zeros(n, dtype=d),
            "yaw_ref": torch.zeros(n, dtype=d),
            "feet_pos_ref": feet,
        }
        model.begin_tick(
            plan, com_pos_w=com, root_quat_xyzw=quat,
            feet_pos_w=feet, applied_action=zero_action if action is None else action,
            previous_action=zero_action if previous is None else previous,
        )
        forces = contact.to(d) * 6.0
        tilted = quat.clone()
        angle = math.radians(75.0) / 2
        tilted[0] = tensor([math.sin(angle), 0, 0, math.cos(angle)])
        for i in range(cfg.baseline.physics_substeps):
            sample_quat = tilted if tilt_once and i == 10 else quat
            model.observe_substep(contact, forces, sample_quat)

        com_end = com.clone()
        com_end[:, 0] += xy_error * cfg.baseline.control_dt
        if low_height:
            com_end[:, 2] = 0.09
        feet_end = feet.clone()
        feet_end[..., 0] += feet_delta
        return model.finish_tick(
            com_pos_w=com_end, root_quat_xyzw=quat,
            feet_pos_w=feet_end, qp_success=qp_success,
        )

    def check(x, y):
        torch.testing.assert_close(x, torch.full_like(x, y), atol=1e-10, rtol=1e-10)

    out = run_tick(0)
    check(out["reward"], 0.0)

    out = run_tick(20)
    check(out["terms"]["contact"], 0.0)
    check(out["reward"], .02 * (1.5 + 1.0 + .6))
    out = run_tick(21)
    check(out["terms"]["contact"], 1.0)
    check(out["reward"], .02 * (1.5 + 1.0 + .6 + .7))
    print("PASS: nominal reward, dt scaling, initial stand and grace tick")

    out = run_tick(22, walking=True, swing=True)
    check(out["terms"]["contact"], 0.0)
    check(out["terms"]["swing"], 1.0)

    out = run_tick(
        23, walking=True, swing=True, local_tick=1,
        action=tensor([[1, -1]] * n),
        previous=tensor([[-1, 1]] * n),
        feet_delta=0.001,
    )
    check(out["terms"]["contact"], 1.0)
    check(out["terms"]["swing"], 1.0)
    check(out["terms"]["slip"], 1.0)
    check(out["terms"]["action_rate"], 1.0)
    print("PASS: swing reference, contact, slip and action-rate terms")

    # Variable gait duration: current and previous actual latched steps.
    model.reset()
    errors = []
    k = 20
    for length, window in ((9, 18), (11, 20), (12, 23)):
        for local in range(length):
            err = 0.001 * k
            errors.append(err)
            out = run_tick(
                k, step_ticks=length, local_tick=local,
                walking=True, xy_error=err,
            )
            check(out["tracking_window_ticks"], window)
            expected = sum(errors[-window:]) / min(len(errors), window)
            check(out["mean_velocity_error"][:, 0], expected)
            check(out["mean_velocity_error"][:, 1], 0.0)
            k += 1

    check(out["terms"]["velocity"], torch.exp(
        torch.tensor(-expected**2 / cfg.reward.velocity_sigma**2, dtype=d)
    ).item())
    assert replace(
        cfg, baseline=replace(cfg.baseline, default_step_ticks=11)
    ).tracking_window_ticks == 22
    print("PASS: adaptive two-step windows 18/20/23 and causal mean")

    model.reset([0])
    err = 0.1
    out = run_tick(k, step_ticks=12, local_tick=3, walking=True, xy_error=err)
    check(out["mean_velocity_error"][0, :1], err)
    expected = sum((errors + [err])[-23:]) / 23
    check(out["mean_velocity_error"][1, :1], expected)
    print("PASS: independent tracking-history reset")

    model.reset()
    out = run_tick(0, low_height=True)
    assert not out["terminated"].any()
    check(out["reward"], 0.0)
    print("PASS: CoM height does not terminate an upright robot")

    # Env 0 exceeds tilt threshold on only one physics substep;
    # env 1 stays upright but has a failed QP. Final orientation is upright.
    qp = torch.tensor([True, False])
    out = run_tick(1, tilt_once=True, qp_success=qp)
    assert out["terminated"].all()
    check(out["reward"], -3.0)
    out = run_tick(2, tilt_once=True, qp_success=qp)
    check(out["reward"], 0.0)
    print("PASS: transient substep tilt and QP failure penalty applied only once")
    print("ALL REWARD TESTS PASSED")


if __name__ == "__main__":
    main()
