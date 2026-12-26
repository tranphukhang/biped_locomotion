"""Asymmetric observations for the V8 PPO policy.

Actor: 37 values, deployable with IMU, encoders and nominal planner.
Critic: 49 values, including privileged Newton state.
"""

import math
import torch

from .config import RLConfig
from ..baseline.planner.contact_scheduler import ContactScheduler
from ..baseline.planner.footstep_planner import FootstepPlanner
from ..baseline.reference_frame import FrameTransform
from ..baseline.rotation_utils import quat_to_matrix


class ObservationBuilder:
    def __init__(self, cfg: RLConfig, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.baseline.device)
        self.dtype = cfg.baseline.dtype

    def _tensor(self, x, shape):
        x = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        if x.shape != shape:
            raise ValueError(f"Expected shape {shape}, got {x.shape}")
        return x

    def _phase(self, phase):
        """Encode a complete left/right gait cycle."""
        step_ticks = phase["step_ticks"].to(self.dtype)
        tick = phase["local_tick"].to(self.dtype)

        # Right swing: first half-cycle; left swing: second half-cycle.
        offset = (phase["swing"] == 0).to(self.dtype) * step_ticks
        angle = math.pi * (tick + offset) / step_ticks

        # Fixed phase when standing.
        angle = torch.where(
            phase["mode"] == ContactScheduler.STAND,
            torch.zeros_like(angle), angle,
        )
        return torch.stack((angle.sin(), angle.cos()), dim=-1)

    @torch.no_grad()
    def actor(self, plan, sensors, previous_action):
        """Actor observation at k, with foot references for k+1."""
        n = self.num_envs

        command = self._tensor(plan["velocity_command"], (n, 3))
        gravity = self._tensor(sensors["projected_gravity"], (n, 3))
        gyro = self._tensor(sensors["gyro"], (n, 3))
        q = self._tensor(sensors["joint_pos"], (n, 10))
        dq = self._tensor(sensors["joint_vel"], (n, 10))
        previous = self._tensor(previous_action, (n, 2))

        # Relative XY references for both feet, in nominal heading frame.
        feet = self._tensor(plan["feet_pos_ref"], (n, 2, 3))
        anchor = self._tensor(plan["body_anchor_ref"], (n, 3))
        yaw = self._tensor(plan["yaw_ref"], (n,))
        feet_xy = FootstepPlanner.rotate_xy(
            feet[..., :2] - anchor[:, None, :2],
            -yaw[:, None],
        )

        obs = torch.cat(
            (
                command,                # 0:3
                gravity,                # 3:6
                gyro,                   # 6:9
                q,                      # 9:19
                dq,                     # 19:29
                self._phase(plan["phase"]),  # 29:31
                feet_xy.reshape(n, 4),  # 31:35: Lx,Ly,Rx,Ry
                previous,               # 35:37
            ),
            dim=-1,
        )

        if obs.shape != (n, self.cfg.actor_obs_dim):
            raise ValueError("Invalid actor observation dimension")

        return obs.to(torch.float32)

    @torch.no_grad()
    def critic(
        self, actor_obs, plan, *,
        root_pos_w, root_quat_xyzw, com_pos_w, com_vel_w,
        foot_normal_forces, contact_friction, env_origins,
    ):
        """Critic adds actual simulation states at tick k.

        All positions from Newton are in the global simulation world.
        Subtract the scene origins before comparing to nominal references.
        """
        n = self.num_envs
        policy = self._tensor(actor_obs, (n, self.cfg.actor_obs_dim))
        root = self._tensor(root_pos_w, (n, 3))
        quat = self._tensor(root_quat_xyzw, (n, 4))
        com = self._tensor(com_pos_w, (n, 3))
        velocity = self._tensor(com_vel_w, (n, 3))
        forces = self._tensor(foot_normal_forces, (n, 2))
        origins = self._tensor(env_origins, (n, 3))

        friction = torch.as_tensor(
            contact_friction, device=self.device, dtype=self.dtype
        )
        if friction.shape == (n,):
            friction = friction[:, None]
        if friction.shape != (n, 1):
            raise ValueError("Expected contact friction [N] or [N, 1]")

        # Convert nominal planning coordinates into environment-world
        # coordinates, then express the errors in nominal heading axes.
        frame = FrameTransform(
            plan["frame_origin_world"], plan["frame_yaw_world"]
        )
        anchor = frame.points_to_old(plan["body_anchor"])
        heading = frame.yaw_to_old(plan["yaw"])

        body_delta = root - origins - anchor
        body_relative = torch.cat(
            (
                FootstepPlanner.rotate_xy(body_delta[:, :2], -heading),
                body_delta[:, 2:3],
            ),
            dim=-1,
        )
        com_relative = FootstepPlanner.rotate_xy(
            (com - origins - anchor)[:, :2], -heading
        )
        com_velocity = FootstepPlanner.rotate_xy(
            velocity[:, :2], -heading
        )

        # Real root yaw from Newton XYZW quaternion.
        R = quat_to_matrix(quat[:, [3, 0, 1, 2]])
        yaw_actual = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        yaw_error = yaw_actual - heading

        yaw_features = torch.stack(
            (yaw_error.sin(), yaw_error.cos()), dim=-1
        )

        obs = torch.cat(
            (
                policy,         # 0:37
                body_relative,  # 37:40
                com_relative,   # 40:42
                com_velocity,   # 42:44
                yaw_features,   # 44:46
                forces,         # 46:48, left/right normal force [N]
                friction,       # 48:49, actual effective coefficient
            ),
            dim=-1,
        )
        if obs.shape != (n, self.cfg.critic_obs_dim):
            raise ValueError("Invalid critic observation dimension")

        return obs.to(torch.float32)

    @torch.no_grad()
    def build(self, plan, sensors, previous_action, **privileged):
        """Observation groups for Isaac Lab and RSL-RL."""
        policy = self.actor(plan, sensors, previous_action)
        critic = self.critic(policy, plan, **privileged)
        return {"policy": policy, "critic": critic}