# Run: python -m master_thesis.rl.tests.test_controller

import mujoco
import torch

from master_thesis.baseline.config import DEFAULT_SCENE_XML
from master_thesis.baseline.planner.contact_scheduler import ContactScheduler
from master_thesis.baseline.planner.motion_planner import MotionPlanner
from master_thesis.baseline.reference_frame import FrameTransform
from master_thesis.baseline.rotation_utils import quat_to_matrix
from master_thesis.baseline.velocity_command import VelocityCommand
from master_thesis.rl.config import RLConfig
from master_thesis.rl.controller import RLController


def check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)


def test_home_and_action(cfg, model):
    c = RLController(cfg, model, 2)
    zero = torch.zeros((2, 3), device=c.device, dtype=c.dtype)
    a = torch.tensor(
        [[0.0, 0.0], [1.5, -2.0]], device=c.device, dtype=c.dtype
    )
    rp = zero[:, :2].clone()
    rp[1, 0] = torch.deg2rad(torch.tensor(4.0, dtype=c.dtype))

    p = c.prepare(zero)
    out = c.step(a, roll_pitch=rp, angular_velocity=zero)

    check(out["pose"]["body_pos_ref"][0], c.home_body_pos)
    check(
        out["pose"]["body_pos_ref"][1] - p["body_anchor_ref"][1],
        torch.tensor([0.03, -0.03, 0.0], dtype=c.dtype),
    )
    check(out["applied_action"], a.clamp(-1.0, 1.0))
    check(
        torch.rad2deg(out["roll_pitch_ref"][1]),
        torch.tensor([-1.8, 0.0], dtype=c.dtype),
    )
    assert out["success"].all()
    print("PASS: home, XY action scaling/clipping and Attitude PD")


def test_six_gaits(cfg, model):
    n = 6
    c = RLController(cfg, model, n)

    # Baseline planner in a fixed world frame, as reference only.
    ref_cmd = VelocityCommand(cfg.baseline, n)
    ref = MotionPlanner(
        cfg.baseline, c.home["feet_pos"][0], n,
        home_yaw=c.home["feet_yaw"][0],
    )

    targets = torch.tensor(
        [
            [0.06, 0.0, 0.0], [-0.06, 0.0, 0.0],
            [0.0, 0.06, 0.0], [0.0, -0.06, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        ],
        device=c.device, dtype=c.dtype,
    )
    zero = torch.zeros_like(targets)
    a = torch.tensor(
        [[0.2, -0.2]], device=c.device, dtype=c.dtype
    ).expand(n, -1)
    max_eq = 0.0
    max_bound = 0.0

    total = cfg.gait_ticks + cfg.final_stop_ticks
    for k in range(total):
        target = targets if k < cfg.gait_ticks else zero
        p = c.prepare(target)

        ref_cmd.set_target(target)
        expected = ref.update(ref_cmd, prediction_ticks=1)

        frame = FrameTransform(
            p["frame_origin_world"], p["frame_yaw_world"]
        )
        check(p["velocity_command"], ref_cmd.current())
        check(
            frame.points_to_old(p["feet_pos_ref"]),
            expected["feet_pos_ref"],
        )
        check(
            frame.yaw_to_old(p["feet_yaw_ref"]),
            expected["feet_yaw_ref"],
        )
        check(
            frame.points_to_old(p["center_xy_ref"]),
            expected["center_xy_ref"],
        )
        check(
            frame.yaw_to_old(p["yaw_ref"]), expected["yaw_ref"]
        )
        assert torch.equal(
            p["phase"]["contact"], expected["phase"]["contact"]
        )

        out = c.step(a, roll_pitch=zero[:, :2], angular_velocity=zero)
        ref_cmd.advance()
        ref.advance()

        # Action must rotate with the nominal body heading.
        yaw = p["yaw_ref"]
        dx = 0.006
        dy = -0.006
        expected_delta = torch.stack(
            (dx * yaw.cos() - dy * yaw.sin(),
             dx * yaw.sin() + dy * yaw.cos()), dim=1
        )
        check(
            out["pose"]["body_pos_ref"][:, :2]
            - p["body_anchor_ref"][:, :2],
            expected_delta,
        )

        assert out["success"].all(), f"QP failed at tick {k}"
        assert out["joint_pos_ref"].shape == (n, 10)
        assert torch.isfinite(out["q_nom"]).all()

        # A frame rebase must not change the world configuration.
        q_world = frame.configuration_to_old(out["q_nom"])
        q_committed = c.frame.world_transform().configuration_to_old(
            c.ik.current()
        )
        check(q_world[:, :3], q_committed[:, :3])
        check(
            quat_to_matrix(q_world[:, 3:7]),
            quat_to_matrix(q_committed[:, 3:7]),
        )
        check(q_world[:, 7:], q_committed[:, 7:])

        max_eq = max(max_eq, float(out["ik"]["equality_residual"].max()))
        max_bound = max(max_bound, float(out["ik"]["bound_residual"].max()))

    assert (c.scheduler.mode == ContactScheduler.STAND).all()
    assert max_eq <= cfg.baseline.qp_constraint_tol
    assert max_bound <= cfg.baseline.qp_constraint_tol

    print(f"PASS: {n * total} nominal QPs, six gaits and stopping")
    print(f"  Max equality residual: {max_eq:.3e}")
    print(f"  Max joint-bound error: {max_bound:.3e}")
    print("PASS: same foot references as baseline, yaw and frame invariance")

    # Partial reset must not disturb other environments.
    q_before = c.ik.current().clone()
    frame_before = c.frame.origin_world.clone()
    tick_before = c.tick.clone()

    c.reset([0])
    check(c.ik.current()[1:], q_before[1:])
    check(c.frame.origin_world[1:], frame_before[1:])
    check(c.tick[1:], tick_before[1:])
    assert c.tick[0] == 0

    print("PASS: independent controller reset")


def main():
    cfg = RLConfig()
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
    test_home_and_action(cfg, model)
    test_six_gaits(cfg, model)
    print("ALL RL CONTROLLER TESTS PASSED")


if __name__ == "__main__":
    main()