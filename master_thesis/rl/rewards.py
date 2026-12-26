"""V8 RL rewards, retaining the V7 R3 reward formulation.

Tracking errors use a causal window sized by the current and previous
latched gait steps. Contact and fall information are sampled at physics
substeps; the reward is emitted once per control tick.
"""

import math
import torch

from .config import RLConfig
from ..baseline.planner.contact_scheduler import ContactScheduler
from ..baseline.reference_frame import FrameTransform
from ..baseline.rotation_utils import quat_to_matrix


class RewardModel:
    def __init__(self, cfg: RLConfig, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.rl_cfg = cfg
        self.cfg = cfg.reward
        self.num_envs = num_envs
        self.device = torch.device(cfg.baseline.device)
        self.dtype = cfg.baseline.dtype
        self.dt = cfg.baseline.control_dt
        self.substeps = cfg.baseline.physics_substeps
        self.rows = torch.arange(num_envs, device=self.device)

        # Prefix sums allow variable window lengths without reallocation.
        # Only one prefix is written/read per environment per control tick.
        history_length = cfg.episode_ticks + 1
        self.xy_prefix = self._zeros(num_envs, history_length, 2)
        self.yaw_prefix = self._zeros(num_envs, history_length)
        self.count = torch.zeros_like(self.rows)

        nominal = cfg.baseline.default_step_ticks
        self.current_step = torch.full_like(self.rows, nominal)
        self.previous_step = torch.full_like(self.rows, nominal)
        self.has_step = torch.zeros_like(self.rows, dtype=torch.bool)

        self.previous_contact = torch.ones(
            (num_envs, 2), device=self.device, dtype=torch.bool
        )
        self.seen_reward = torch.zeros_like(self.rows, dtype=torch.bool)
        self.grace = torch.zeros_like(self.rows)
        self.terminated = torch.zeros_like(self.rows, dtype=torch.bool)

        self.contact_sum = self._zeros(num_envs)
        self.force_sum = self._zeros(num_envs, 2)
        self.fallen = torch.zeros_like(self.terminated)
        self.samples = 0
        self._start = None

    def _zeros(self, *shape):
        return torch.zeros(*shape, device=self.device, dtype=self.dtype)

    def _tensor(self, x, shape):
        x = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        if x.shape != shape:
            raise ValueError(f"Expected shape {shape}, got {x.shape}")
        return x

    def _bool(self, x, shape):
        x = torch.as_tensor(x, device=self.device, dtype=torch.bool)
        if x.shape != shape:
            raise ValueError(f"Expected shape {shape}, got {x.shape}")
        return x

    def _indices(self, env_ids=None):
        if env_ids is None:
            return self.rows
        return torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        ).reshape(-1)

    @staticmethod
    def _yaw(quat_xyzw):
        R = quat_to_matrix(quat_xyzw[:, [3, 0, 1, 2]])
        return torch.atan2(R[:, 1, 0], R[:, 0, 0])

    @staticmethod
    def _tilt_cos(quat_xyzw):
        q = torch.nn.functional.normalize(quat_xyzw, dim=-1)
        return (1 - 2 * (q[:, 0].square() + q[:, 1].square())).clamp(-1, 1)

    @torch.no_grad()
    def reset(self, env_ids=None):
        if self._start is not None:
            raise RuntimeError("Finish the reward tick before reset")

        ids = self._indices(env_ids)
        self.count[ids] = 0
        self.xy_prefix[ids, 0] = 0.0
        self.yaw_prefix[ids, 0] = 0.0

        nominal = self.rl_cfg.baseline.default_step_ticks
        self.current_step[ids] = nominal
        self.previous_step[ids] = nominal
        self.has_step[ids] = False
        self.previous_contact[ids] = True
        self.seen_reward[ids] = False
        self.grace[ids] = 0
        self.terminated[ids] = False
        self.contact_sum[ids] = 0.0
        self.force_sum[ids] = 0.0
        self.fallen[ids] = False

    @torch.no_grad()
    def begin_tick(
        self, plan, *, com_pos_w, root_quat_xyzw, feet_pos_w,
        applied_action, previous_action,
    ):
        """Snapshot physical state at k and the planner references for k+1."""
        if self._start is not None:
            raise RuntimeError("Call finish_tick() before begin_tick()")

        n = self.num_envs
        phase = plan["phase"]
        contact = self._bool(phase["contact"], (n, 2))
        valid = (plan["tick"] >= self.rl_cfg.baseline.stand_ticks)
        valid = valid & ~self.terminated

        # Actual step timing is latched by ContactScheduler at boundaries.
        new_step = (
            (phase["mode"] != ContactScheduler.STAND)
            & (phase["local_tick"] == 0)
        )
        length = phase["step_ticks"]
        previous = torch.where(self.has_step, self.current_step, length)
        self.previous_step = torch.where(
            new_step, previous, self.previous_step
        )
        self.current_step = torch.where(new_step, length, self.current_step)
        self.has_step |= new_step

        changed = (contact != self.previous_contact).any(dim=1)
        grace_start = valid & (changed | ~self.seen_reward)
        self.grace = torch.where(
            grace_start, torch.full_like(self.grace, self.cfg.contact_grace_ticks),
            self.grace,
        )

        frame = FrameTransform(
            plan["frame_origin_world"], plan["frame_yaw_world"]
        )

        # The command-based center displacement is the executed
        # nominal velocity reference, including the velocity ramp.
        reference_delta = frame.vectors_to_old(
            plan["center_xy_ref"] - plan["center_xy"]
        )
        reference_yaw_delta = plan["yaw_ref"] - plan["yaw"]

        self._start = {
            "plan": plan,
            "valid": valid,
            "contact": contact,
            "com": self._tensor(com_pos_w, (n, 3)).clone(),
            "yaw": self._yaw(self._tensor(root_quat_xyzw, (n, 4))),
            "feet": self._tensor(feet_pos_w, (n, 2, 3)).clone(),
            "ref_velocity": reference_delta / self.dt,
            "ref_yaw_rate": reference_yaw_delta / self.dt,
            "action": self._tensor(applied_action, (n, 2)).clone(),
            "previous_action": self._tensor(previous_action, (n, 2)).clone(),
            "frame": frame,
        }

        self.contact_sum.zero_()
        self.force_sum.zero_()
        self.fallen.zero_()
        self.samples = 0

    @torch.no_grad()
    def observe_substep(
        self, actual_contact, foot_normal_forces,
        root_quat_xyzw,
    ):
        """Collect geometric contact, normal loads and tilt-based fall evidence."""
        if self._start is None:
            raise RuntimeError("Call begin_tick() before substep sampling")

        n = self.num_envs
        hit = self._bool(actual_contact, (n, 2))
        loads = self._tensor(foot_normal_forces, (n, 2)).abs()
        quat = self._tensor(root_quat_xyzw, (n, 4))

        match = (hit == self._start["contact"]).to(self.dtype).mean(dim=1)
        self.contact_sum += match
        self.force_sum += loads

        self.fallen |= self._tilt_cos(quat) < math.cos(self.cfg.fall_tilt)
        self.samples += 1

    def _tracking_errors(self, xy_error, yaw_error, valid):
        # Prefix sums over rewarded ticks, starting at zero on reset.
        count = self.count + valid.to(torch.long)
        xy = (
            self.xy_prefix[self.rows, self.count]
            + xy_error * valid[:, None]
        )
        yaw = self.yaw_prefix[self.rows, self.count] + yaw_error * valid

        self.xy_prefix[self.rows, count] = xy
        self.yaw_prefix[self.rows, count] = yaw
        self.count = count

        window = self.current_step + self.previous_step
        used = torch.minimum(window, count)
        start = count - used
        denom = used.clamp_min(1).to(self.dtype)

        xy_mean = (xy - self.xy_prefix[self.rows, start]) / denom[:, None]
        yaw_mean = (yaw - self.yaw_prefix[self.rows, start]) / denom
        return xy_mean, yaw_mean, window

    @torch.no_grad()
    def finish_tick(
        self, *, com_pos_w, root_quat_xyzw, feet_pos_w, qp_success,
    ):
        """Calculate the reward for transition k -> k+1."""
        if self._start is None:
            raise RuntimeError("Call begin_tick() before finish_tick()")
        if self.samples != self.substeps:
            raise RuntimeError("Expected one contact sample per physics substep")

        n = self.num_envs
        s = self._start
        plan = s["plan"]
        valid = s["valid"]
        phase = plan["phase"]

        com = self._tensor(com_pos_w, (n, 3))
        quat = self._tensor(root_quat_xyzw, (n, 4))
        feet = self._tensor(feet_pos_w, (n, 2, 3))
        qp_success = self._bool(qp_success, (n,))

        # Velocity errors at corresponding time intervals.
        xy_error = (com[:, :2] - s["com"][:, :2]) / self.dt - s["ref_velocity"]
        dyaw = self._yaw(quat) - s["yaw"]
        yaw_rate = torch.atan2(dyaw.sin(), dyaw.cos()) / self.dt

        ev, ew, window = self._tracking_errors(
            xy_error, yaw_rate - s["ref_yaw_rate"], valid
        )

        # Swing foot tracking relative to its supporting foot.
        swing = phase["swing"].clamp(0, 1)
        stance = 1 - swing
        actual_delta = feet[self.rows, swing] - feet[self.rows, stance]
        ref_feet = plan["feet_pos_ref"]
        ref_delta = ref_feet[self.rows, swing] - ref_feet[self.rows, stance]
        ref_delta = s["frame"].vectors_to_old(ref_delta)
        swing_error = actual_delta - ref_delta

        tilt = self._tilt_cos(quat).acos()
        avg_force = self.force_sum / self.substeps
        loaded = s["contact"] & (avg_force > self.cfg.contact_force_threshold)
        foot_speed = (feet[..., :2] - s["feet"][..., :2]).norm(dim=-1) / self.dt
        slip = (foot_speed / self.cfg.slip_speed_scale).square().clamp_max(1.0)

        terms = {
            "velocity": torch.exp(-ev.square().sum(dim=1) / self.cfg.velocity_sigma**2),
            "yaw": torch.exp(-ew.square() / self.cfg.yaw_sigma**2),
            "tilt": torch.exp(-tilt.square() / self.cfg.tilt_sigma**2),
            "swing": torch.exp(
                -swing_error.square().sum(dim=1) / self.cfg.swing_sigma**2
            ) * phase["ssp"],
            "contact": (self.contact_sum / self.substeps) * (self.grace == 0),
            "slip": (slip * loaded).sum(dim=1) / loaded.sum(dim=1).clamp_min(1),
            "action_rate": (s["action"] - s["previous_action"]).square().sum(dim=1) / 8.0,
        }
        terms = {name: value * valid for name, value in terms.items()}

        weights = {
            "velocity": self.cfg.velocity_weight,
            "yaw": self.cfg.yaw_weight,
            "tilt": self.cfg.tilt_weight,
            "swing": self.cfg.swing_weight,
            "contact": self.cfg.contact_weight,
            "slip": self.cfg.slip_weight,
            "action_rate": self.cfg.action_rate_weight,
        }

        failure = self.fallen | ~qp_success
        new_failure = failure & ~self.terminated
        self.terminated |= failure

        # Keep the original reward calculation. The contributions below
        # already include their weights and control timestep for logging.
        weighted = {
            name: weights[name] * value for name, value in terms.items()
        }
        failure_penalty = self.cfg.failure_penalty * new_failure.to(self.dtype)
        reward = self.dt * sum(weighted.values()) + failure_penalty

        reward_terms = {
            name: self.dt * value for name, value in weighted.items()
        }
        reward_terms["termination"] = failure_penalty

        # Report each cause at the tick that first terminates an episode.
        # Both may be true if tilt and QP failure occur simultaneously.
        termination_terms = {
            "tilt": new_failure & self.fallen,
            "qp_failure": new_failure & ~qp_success,
        }

        self.previous_contact.copy_(s["contact"])
        self.seen_reward |= valid
        self.grace.sub_(1).clamp_min_(0)
        self._start = None

        return {
            "reward": reward,
            "terminated": self.terminated.clone(),
            "terms": terms,
            "reward_terms": reward_terms,
            "termination_terms": termination_terms,
            "mean_normal_forces": avg_force,
            "tracking_window_ticks": window.clone(),
            "mean_velocity_error": ev,
            "mean_yaw_error": ew,
        }
