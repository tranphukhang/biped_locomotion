"""RL body reference controller, independent of the physics backend.

The actor replaces LIPM-MPC body XY generation. All other control
modules are imported from the model-based baseline.
"""

import torch

from .config import RLConfig
from ..baseline.kinematics import RobotKinematics
from ..baseline.reference_frame import ReferenceFrame
from ..baseline.velocity_command import VelocityCommand
from ..baseline.planner.contact_scheduler import ContactScheduler
from ..baseline.planner.footstep_planner import FootstepPlanner
from ..baseline.planner.swing_trajectory import SwingTrajectory
from ..baseline.pose_reference import PoseReference
from ..baseline.attitude_pd import AttitudePD
from ..baseline.qp_ik.weighted_qp_ik import WeightedQPIK


class RLController:
    def __init__(self, cfg: RLConfig, model, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.rl_cfg = cfg
        self.cfg = cfg.baseline
        self.num_envs = num_envs
        self.device = torch.device(self.cfg.device)
        self.dtype = self.cfg.dtype

        self.frame = ReferenceFrame(self.cfg, num_envs)
        self.kinematics = RobotKinematics(self.cfg, model)
        self.home = self.kinematics.home()

        home_feet = self.home["feet_pos"][0]
        home_yaw = self.home["feet_yaw"][0]

        self.command = VelocityCommand(self.cfg, num_envs)
        self.scheduler = ContactScheduler(self.cfg, num_envs)
        self.footstep = FootstepPlanner(self.cfg, home_feet, num_envs)
        self.swing = SwingTrajectory(
            self.cfg, home_feet, num_envs, home_yaw
        )
        self.attitude_pd = AttitudePD(self.cfg, num_envs)
        self.ik = WeightedQPIK(self.cfg, self.kinematics, num_envs)

        self.center_xy = self.footstep.home_center_xy.clone()
        self.yaw = torch.zeros(
            num_envs, device=self.device, dtype=self.dtype
        )

        self.home_body_pos = self.home["body_pos"][0].clone()
        self.home_feet_rot = self.home["feet_rot"][0].clone()
        self.home_feet_yaw = home_yaw.clone()
        self.body_center_offset = (
            self.home_body_pos[:2] - home_feet[:, :2].mean(dim=0)
        )

        self.action_scale = torch.tensor(
            cfg.action_scale_xy, device=self.device, dtype=self.dtype
        )
        self.tick = torch.zeros(
            num_envs, device=self.device, dtype=torch.long
        )
        self.one_tick = torch.ones_like(self.tick)
        self._prepared = None

    def _indices(self, env_ids=None):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        ).reshape(-1)

    @torch.no_grad()
    def reset(self, env_ids=None):
        """Reset only selected nominal environments between ticks."""
        if self._prepared is not None:
            raise RuntimeError("Complete step() before reset()")

        ids = self._indices(env_ids)
        self.frame.reset(ids)
        self.command.reset(ids)
        self.scheduler.reset(ids)
        self.footstep.reset(ids)
        self.swing.reset(ids)
        self.attitude_pd.reset(ids)
        self.ik.reset(ids)

        self.center_xy[ids] = self.footstep.home_center_xy[ids]
        self.yaw[ids] = 0.0
        self.tick[ids] = 0

    def home_joint_positions(self):
        return self.kinematics.q_home[None, 7:].expand(
            self.num_envs, -1
        ).clone()

    def world_yaw(self):
        return self.frame.yaw_world + self.yaw

    def stand_ready(self):
        _, stopped = self.command.stop_signals()
        return (self.scheduler.mode == ContactScheduler.STAND) & stopped

    def _body_anchor(self, center, yaw):
        """Command-based body position with fixed home height."""
        xy = center + FootstepPlanner.rotate_xy(
            self.body_center_offset, yaw
        )
        z = self.home_body_pos[2].expand(self.num_envs, 1)
        return torch.cat((xy, z), dim=-1)

    @torch.no_grad()
    def prepare(self, target_velocity):
        """Prepare tick k references before the actor chooses its action.

        Call once per control tick. Returned data are expressed in the
        planning frame at tick k, including references for k+1.
        """
        if self._prepared is not None:
            raise RuntimeError("Call step() before preparing again")

        self.command.set_target(target_velocity)
        stop_requested, stopped = self.command.stop_signals()
        self.scheduler.update(
            self.command.target, stop_requested, stopped
        )
        phase = self.scheduler.current()

        # Reuse the baseline command integration and swing planning.
        # Only a single-step velocity preview is needed for landing.
        preview = self.command.preview(self.cfg.default_step_ticks)
        landing = self.footstep.update(
            self.center_xy, self.yaw, preview, phase
        )
        feet = self.swing.update(phase, landing)
        feet_next = self.swing.sample(phase, offset_ticks=1)

        center_next, yaw_next = self.footstep.integrate_command(
            self.center_xy, self.yaw, preview[:, :2], self.one_tick
        )

        self._prepared = {
            "tick": self.tick.clone(),
            "frame_origin_world": self.frame.origin_world.clone(),
            "frame_yaw_world": self.frame.yaw_world.clone(),
            "velocity_command": self.command.current(),
            "phase": phase,
            "landing": landing,
            "feet_pos": feet["feet_pos"],
            "feet_yaw": feet["feet_yaw"],
            "feet_pos_ref": feet_next["feet_pos"],
            "feet_yaw_ref": feet_next["feet_yaw"],
            "swing_height": feet_next["swing_height"],
            "center_xy": self.center_xy.clone(),
            "yaw": self.yaw.clone(),
            "center_xy_ref": center_next,
            "yaw_ref": yaw_next,
            "body_anchor": self._body_anchor(self.center_xy, self.yaw),
            "body_anchor_ref": self._body_anchor(center_next, yaw_next),
        }
        return self._prepared

    def _rebase_completed_steps(self, finished):
        ids = torch.nonzero(finished, as_tuple=True)[0]
        if ids.numel() == 0:
            return

        change = self.frame.rebase(
            self.center_xy[ids], self.yaw[ids], env_ids=ids
        )

        self.footstep.rebase(change, ids)
        self.swing.rebase(change, ids)
        self.ik.rebase(change, ids)
        self.center_xy[ids] = change.points_to_new(self.center_xy[ids])
        self.yaw[ids] = change.yaw_to_new(self.yaw[ids])

    @torch.no_grad()
    def step(self, action, *, roll_pitch, angular_velocity):
        """Apply the actor action and commit one nominal control tick."""
        if self._prepared is None:
            raise RuntimeError("Call prepare() before step()")

        plan = self._prepared
        action = torch.as_tensor(
            action, device=self.device, dtype=self.dtype
        )
        if action.shape != (self.num_envs, 2):
            raise ValueError("Expected action shape [num_envs, 2]")

        applied = action.clamp(-1.0, 1.0)
        delta_xy = FootstepPlanner.rotate_xy(
            applied * self.action_scale, plan["yaw_ref"]
        )

        # Direct XY reference, NOT a residual on LIPM-MPC.
        anchor = plan["body_anchor_ref"]
        body_pos_ref = torch.cat(
            (anchor[:, :2] + delta_xy, anchor[:, 2:3]), dim=-1
        )

        roll_pitch_ref = self.attitude_pd.step(
            roll_pitch, angular_velocity
        )
        body_rot_ref = (
            PoseReference.rotation_z(plan["yaw_ref"])
            @ PoseReference.rotation_yx(roll_pitch_ref)
        )
        feet_rot_ref = (
            PoseReference.rotation_z(
                plan["feet_yaw_ref"] - self.home_feet_yaw
            )
            @ self.home_feet_rot
        )

        pose = {
            "body_pos_ref": body_pos_ref,
            "body_rot_ref": body_rot_ref,
            "feet_pos_ref": plan["feet_pos_ref"],
            "feet_rot_ref": feet_rot_ref,
        }
        ik_out = self.ik.update(pose, plan["phase"]["contact"])

        # Advance the nominal modules exactly once.
        self.center_xy = plan["center_xy_ref"].clone()
        self.yaw = plan["yaw_ref"].clone()

        self.command.advance()
        self.scheduler.advance()
        self.ik.advance()
        self.tick += 1

        finished = self.scheduler.current()["step_finished"]
        self._rebase_completed_steps(finished)
        self._prepared = None

        return {
            "tick": plan["tick"],
            "velocity_command": plan["velocity_command"],
            "applied_action": applied,
            "joint_pos_ref": ik_out["joint_pos_ref"],
            "q_nom": ik_out["q_next"],
            "success": ik_out["success"],
            "step_finished": finished,
            "frame_origin_world": plan["frame_origin_world"],
            "frame_yaw_world": plan["frame_yaw_world"],
            "planner": plan,
            "roll_pitch_ref": roll_pitch_ref,
            "pose": pose,
            "ik": ik_out,
        }