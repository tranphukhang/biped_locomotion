# Run: python -m master_thesis.rl.tests.test_observations

import math
import torch

from master_thesis.baseline.planner.contact_scheduler import ContactScheduler
from master_thesis.baseline.planner.footstep_planner import FootstepPlanner
from master_thesis.rl.config import RLConfig
from master_thesis.rl.observations import ObservationBuilder


def main():
    cfg = RLConfig()
    d = cfg.baseline.dtype
    n = 3
    b = ObservationBuilder(cfg, n)

    def tensor(x):
        return torch.tensor(x, dtype=d)

    def check(a, expected):
        torch.testing.assert_close(a, expected.to(a.dtype), atol=1e-6, rtol=1e-6)

    anchor = tensor([[0.01, 0.02, 0.28]] * n)
    next_anchor = anchor + tensor([[0.001, 0.0, 0.0]] * n)
    feet_relative = tensor(
        [[[0.01, 0.06], [-0.02, -0.06]]] * n
    )
    feet = torch.cat(
        (next_anchor[:, None, :2] + feet_relative, torch.zeros(n, 2, 1, dtype=d)),
        dim=-1,
    )
    phase = {
        "mode": torch.tensor([ContactScheduler.WALK, ContactScheduler.WALK,
                              ContactScheduler.STAND]),
        "local_tick": torch.tensor([2, 2, 0]),
        "step_ticks": torch.full((n,), 10),
        "swing": torch.tensor([1, 0, -1]),
    }
    plan = {
        "velocity_command": tensor([[0.04, 0, 0], [0, 0.03, 0], [0, 0, 0]]),
        "phase": phase,
        "feet_pos_ref": feet,
        "body_anchor": anchor,
        "body_anchor_ref": next_anchor,
        "yaw": torch.zeros(n, dtype=d),
        "yaw_ref": torch.zeros(n, dtype=d),
        "frame_origin_world": torch.zeros(n, 2, dtype=d),
        "frame_yaw_world": torch.zeros(n, dtype=d),
    }
    sensors = {
        "projected_gravity": tensor([[0, 0, -1]] * n),
        "gyro": tensor([[0.1, 0.2, 0.3]] * n),
        "joint_pos": torch.zeros(n, 10, dtype=d),
        "joint_vel": torch.ones(n, 10, dtype=d),
    }
    previous = tensor([[0.2, -0.3]] * n)
    origins = tensor([[0, 0, 0], [2, 0, 0], [4, 2, 0]])
    body_error = tensor([[0.01, -0.02, 0.005]] * n)
    com_error = tensor([[-0.02, 0.01, -0.09]] * n)
    velocity = tensor([[0.03, -0.01, 0.0]] * n)
    yaw_error = tensor([0.2, -0.4, 0.1])

    def quat(yaw):
        z = torch.zeros_like(yaw)
        return torch.stack((z, z, torch.sin(yaw/2), torch.cos(yaw/2)), dim=-1)

    state = dict(
        root_pos_w=anchor + body_error + origins,
        root_quat_xyzw=quat(yaw_error),
        com_pos_w=anchor + com_error + origins,
        com_vel_w=velocity,
        foot_normal_forces=tensor([[5, 6], [12, 0], [6, 6]]),
        contact_friction=tensor([0.56, 0.8, 1.04]),
        env_origins=origins,
    )

    out = b.build(plan, sensors, previous, **state)
    actor, critic = out["policy"], out["critic"]
    assert actor.shape == (n, 37) and critic.shape == (n, 49)
    assert actor.dtype == critic.dtype == torch.float32

    check(actor[:, :3], plan["velocity_command"])
    check(actor[:, 3:6], sensors["projected_gravity"])
    check(actor[:, 6:9], sensors["gyro"])
    check(actor[:, 9:19], sensors["joint_pos"])
    check(actor[:, 19:29], sensors["joint_vel"])

    angle = tensor([0.2 * math.pi, 1.2 * math.pi, 0.0])
    check(actor[:, 29:31], torch.stack((angle.sin(), angle.cos()), dim=-1))
    check(actor[:, 31:35], feet_relative.reshape(n, 4))
    check(actor[:, 35:37], previous)
    check(critic[:, :37], actor)
    check(critic[:, 37:40], body_error)
    check(critic[:, 40:42], com_error[:, :2])
    check(critic[:, 42:44], velocity[:, :2])
    check(critic[:, 44:46], torch.stack((yaw_error.sin(), yaw_error.cos()), dim=-1))
    check(critic[:, 46:48], state["foot_normal_forces"])
    check(critic[:, 48], state["contact_friction"])

    print("PASS: exact 37/49 observation layout and phase convention")

    # Change privileged states only; actor cannot receive them.
    changed = dict(state)
    changed["contact_friction"] = tensor([1.0, 1.0, 1.0])
    changed["foot_normal_forces"] = tensor([[1, 1], [2, 2], [3, 3]])
    changed_out = b.build(plan, sensors, previous, **changed)
    check(changed_out["policy"], actor)
    assert not torch.equal(changed_out["critic"], critic)
    print("PASS: no privileged information leaks into actor")

    # Transform the entire environment by an SE(2) rigid transform.
    phi = tensor([0.7, -1.1, 2.3])
    translation = tensor([[1, 2], [-2, 0.4], [0.1, -0.8]])

    def transform_points(p):
        xy = FootstepPlanner.rotate_xy(p[:, :2] - origins[:, :2], phi)
        return torch.cat(
            (xy + translation + origins[:, :2], p[:, 2:3]), dim=-1
        )

    rotated_plan = dict(plan)
    rotated_plan["frame_origin_world"] = translation
    rotated_plan["frame_yaw_world"] = phi

    rotated_state = dict(state)
    rotated_state["root_pos_w"] = transform_points(state["root_pos_w"])
    rotated_state["com_pos_w"] = transform_points(state["com_pos_w"])
    rotated_state["root_quat_xyzw"] = quat(yaw_error + phi)
    rotated_state["com_vel_w"] = torch.cat(
        (FootstepPlanner.rotate_xy(velocity[:, :2], phi), velocity[:, 2:3]),
        dim=-1,
    )

    rotated = b.build(rotated_plan, sensors, previous, **rotated_state)
    check(rotated["policy"], actor)
    check(rotated["critic"], critic)

    print("PASS: translation, heading and environment-origin invariance")

    # The actor's two foot offsets rotate with its nominal heading.
    new_plan = dict(plan)
    new_plan["yaw_ref"] = phi
    new_plan["feet_pos_ref"] = torch.cat(
        (
            next_anchor[:, None, :2]
            + FootstepPlanner.rotate_xy(feet_relative, phi[:, None]),
            feet[..., 2:3],
        ),
        dim=-1,
    )
    check(b.actor(new_plan, sensors, previous), actor)

    print("PASS: foot reference rotation in actor")
    print("ALL OBSERVATION TESTS PASSED")


if __name__ == "__main__":
    main()