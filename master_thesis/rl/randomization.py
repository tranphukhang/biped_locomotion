"""V8 domain randomization, Isaac Lab 3.1 / Newton MJWarp.

All options are disabled by default. The nominal baseline is untouched.
Physical parameters are sampled at episode reset; optional command jitter
is sampled once per control tick, not at physics frequency.
"""

import math
import torch
import warp as wp

from isaaclab.actuators.newton import read_group_parameter, write_group_parameter
from ..newton_backend.firmware_profile import FirmwareProfile
from .config import RLConfig


@torch.no_grad()
def sample_initial_joint_pos(cfg: RLConfig, nominal_home: torch.Tensor):
    """Sample actual initial joint pose for selected reset environments.

    nominal_home has shape (number of reset environments, number of joints).
    The nominal planner/QP home and encoder calibration remain unchanged.
    """
    if not cfg.domain.home_randomization_enabled:
        return nominal_home.clone()

    lo, hi = cfg.domain.home_offset_counts
    counts = torch.randint(
        lo, hi + 1, nominal_home.shape, device=nominal_home.device
    )
    radians_per_count = 2.0 * math.pi / cfg.sensors.encoder_counts_per_rev
    return nominal_home + counts.to(nominal_home.dtype) * radians_per_count


class RandomizedFirmwareProfile(FirmwareProfile):
    """Variable delay with the existing firmware rate limit.

    Later packets cannot be overwritten by older packets arriving late.
    The normal, fixed-delay FirmwareProfile remains the ideal-mode path.
    """

    def __init__(self, cfg, joint_pos, max_delay_steps):
        super().__init__(cfg, joint_pos)
        self.capacity = max_delay_steps + 1
        n = joint_pos.shape[0]
        self.rows = torch.arange(n, device=joint_pos.device)

        self._fifo = self.reference.unsqueeze(0).repeat(self.capacity, 1, 1)
        self.sent = torch.full(
            (self.capacity, n), -1, device=joint_pos.device, dtype=torch.long
        )
        self.due = torch.zeros_like(self.sent)
        self.last = torch.full_like(self.rows, -1)
        self.delayed = joint_pos.clone()
        self.lag = torch.full_like(self.rows, self.delay_steps)
        self.clock = 0

    @torch.no_grad()
    def set_command_delay(self, delay_steps):
        lag = torch.as_tensor(
            delay_steps, device=self.reference.device, dtype=torch.long
        )
        if lag.shape != self.lag.shape:
            raise ValueError("Invalid delay shape")
        if torch.any((lag < 0) | (lag >= self.capacity)):
            raise ValueError("Delay exceeds the allocated FIFO")
        self.lag.copy_(lag)

    @torch.no_grad()
    def reset(self, joint_pos, env_ids=None):
        super().reset(joint_pos, env_ids)
        ids = slice(None) if env_ids is None else env_ids

        self.sent[:, ids] = -1
        self.last[ids] = -1
        self.delayed[ids] = joint_pos
        self.lag[ids] = self.delay_steps

        if env_ids is None:
            self.clock = 0

    @torch.no_grad()
    def step(self, target):
        if (target.shape != self.reference.shape
                or target.device != self.reference.device
                or target.dtype != self.reference.dtype):
            raise ValueError("Invalid firmware target")

        self._fifo[self._cursor].copy_(target)
        self.sent[self._cursor] = self.clock
        self.due[self._cursor] = self.clock + self.lag

        ready = (self.sent >= 0) & (self.due <= self.clock)
        best, index = torch.where(
            ready, self.sent, torch.full_like(self.sent, -1)
        ).max(dim=0)

        fresh = best > self.last
        received = self._fifo[index, self.rows]
        self.delayed = torch.where(fresh[:, None], received, self.delayed)
        self.last = torch.where(fresh, best, self.last)

        # Same rate limiter and initial-tick hold as FirmwareProfile.
        delta = (self.delayed - self.reference).clamp(-self.max_step, self.max_step)
        self.reference.add_(delta.masked_fill(self._first, 0.0))
        self._first.fill_(False)

        self.clock += 1
        self._cursor = (self._cursor + 1) % self.capacity
        return self.reference


class DomainRandomizer:
    def __init__(self, cfg: RLConfig, sim, robot):
        self.cfg = cfg
        self.domain = cfg.domain
        self.robot = robot
        self.sim = sim
        self.device = robot.data.body_mass.torch.device
        self.dtype = robot.data.body_mass.torch.dtype
        self.n = robot.data.body_mass.torch.shape[0]
        self.rows = torch.arange(self.n, device=self.device)
        self.base_id = robot.body_names.index("base_link")

        # Cache nominal physical properties once, never a randomized copy.
        self.mass0 = robot.data.body_mass.torch.clone()
        self.inertia0 = robot.data.body_inertia.torch.clone()
        self.com0 = robot.data.body_com_pos_b.torch.clone()
        self.armature0 = robot.data.joint_armature.torch.clone()

        # With the V8 ground priority, ground material is authoritative.
        # MJWarp stores separate geom-friction values for every world.
        backend = sim.backend_manager.backend
        self.geom_friction = wp.to_torch(backend.solver.mjw_model.geom_friction)
        mapping = wp.to_torch(backend.solver.mjc_geom_to_newton_shape)
        from .terrain import ground_shape_id

        ground_id = ground_shape_id(backend.model, cfg.terrain.mode)
        ground_mask = mapping == ground_id
        if not torch.all(ground_mask.sum(dim=1) == 1):
            raise ValueError("Expected one ground geom per world")
        if self.geom_friction.shape[0] != self.n:
            raise ValueError("MJWarp ground friction is not world-batched")
        self.ground_geom = ground_mask.long().argmax(dim=1)
        self.mu0 = self.contact_friction().clone()

        self.actuator_nominal = {}
        if self.domain.enabled:
            for name in robot.cfg.actuators:
                self.actuator_nominal[name] = read_group_parameter(
                    robot.actuators, name, "drive", "friction_scale"
                ).clone()

        nominal = round(cfg.baseline.actuator_command_delay / cfg.baseline.physics_dt)
        self.base_delay = torch.full_like(self.rows, nominal)
        self.delay_bounds = (
            self._tick_bounds(self.domain.actuator_delay_range_s, cfg.baseline.physics_dt)
            if self.domain.enabled else (nominal, nominal)
        )
        self.jitter_bounds = (
            self._tick_bounds(self.domain.command_jitter_range_s, cfg.baseline.physics_dt)
            if self.domain.jitter_enabled else (0, 0)
        )
        if self.delay_bounds[0] < 0 or self.delay_bounds[0] + self.jitter_bounds[0] < 0:
            raise ValueError("Total actuator delay cannot be negative")
        self.max_delay_steps = max(
            nominal, self.delay_bounds[1] + self.jitter_bounds[1]
        )

        self.push_wait = torch.zeros_like(self.rows)
        self.push_remaining = torch.zeros_like(self.rows)
        self.push_force = torch.zeros((self.n, 3), device=self.device, dtype=self.dtype)

        if self.domain.push_enabled:
            self.push_interval = self._tick_bounds(
                self.domain.push_interval_range_s, cfg.baseline.control_dt
            )
            self.push_duration = self._tick_bounds(
                self.domain.push_duration_range_s, cfg.baseline.control_dt
            )
            if min(self.push_interval[0], self.push_duration[0]) <= 0:
                raise ValueError("Push interval/duration must be positive")
            lo, hi = self.domain.push_force_range_n
            if not 0 <= lo <= hi:
                raise ValueError("Push force magnitude must be nonnegative")

    @staticmethod
    def _tick_bounds(bounds, dt):
        lo, hi = bounds
        first = math.ceil(lo / dt - 1e-9)
        last = math.floor(hi / dt + 1e-9)
        if first > last:
            raise ValueError("Range contains no valid discrete ticks")
        return first, last

    def _ids(self, env_ids):
        if env_ids is None:
            return self.rows
        return torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)

    def _uniform(self, shape, bounds):
        lo, hi = bounds
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError("Invalid randomization range")
        return lo + (hi - lo) * torch.rand(
            shape, device=self.device, dtype=self.dtype
        )

    def _integer(self, n, bounds):
        return torch.randint(bounds[0], bounds[1] + 1, (n,), device=self.device)

    def contact_friction(self):
        """Read the actual effective sliding friction of the V8 ground."""
        return self.geom_friction[self.rows, self.ground_geom, 0]

    def make_firmware_profile(self, joint_pos):
        if not self.domain.enabled and not self.domain.jitter_enabled:
            return FirmwareProfile(self.cfg.baseline, joint_pos)
        return RandomizedFirmwareProfile(
            self.cfg.baseline, joint_pos, self.max_delay_steps
        )

    @torch.no_grad()
    def reset(self, env_ids=None):
        """Apply physical randomization only to reset environments."""
        ids = self._ids(env_ids)
        n = ids.numel()
        if n == 0:
            return

        if self.domain.enabled:
            scale = self._uniform((n, self.mass0.shape[1]), self.domain.leg_mass_scale)
            scale[:, self.base_id] = self._uniform((n,), self.domain.base_mass_scale)

            self.robot.set_masses_index(
                masses=self.mass0[ids] * scale, env_ids=ids
            )
            self.robot.set_inertias_index(
                inertias=self.inertia0[ids] * scale[..., None], env_ids=ids
            )
            com = self.com0[ids].clone()
            com[:, self.base_id] += self._uniform((n, 3), self.domain.base_com_offset_m)
            self.robot.set_coms_index(coms=com, env_ids=ids)

            armature = self.armature0[ids] * self._uniform(
                self.armature0[ids].shape, self.domain.armature_scale
            )
            self.robot.write_joint_armature_to_sim_index(armature=armature, env_ids=ids)

            self.geom_friction[ids, self.ground_geom[ids], 0] = self._uniform(
                (n,), self.domain.contact_friction_range
            )

            # One common supply voltage and friction multiplier per robot.
            voltage = self._uniform((n, 1), self.domain.actuator_voltage_range_v)
            friction = self._uniform((n, 1), self.domain.bam_friction_scale)
            for name, nominal in self.actuator_nominal.items():
                write_group_parameter(
                    self.robot.actuators, name, "drive", "vin",
                    voltage.expand(n, nominal.shape[1]).contiguous(), env_ids=ids
                )
                write_group_parameter(
                    self.robot.actuators, name, "drive", "friction_scale",
                    nominal[ids] * friction, env_ids=ids
                )

            self.base_delay[ids] = self._integer(n, self.delay_bounds)

        self.push_remaining[ids] = 0
        self.push_force[ids] = 0.0
        if self.domain.push_enabled:
            self.push_wait[ids] = self._integer(n, self.push_interval)
            self.robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=self.push_force[ids, None, :],
                torques=torch.zeros_like(self.push_force[ids, None, :]),
                body_ids=[self.base_id], env_ids=ids, is_global=True,
            )

    @torch.no_grad()
    def command_delay(self):
        """Sample optional jitter exactly once per control command."""
        if not self.domain.jitter_enabled:
            return self.base_delay.clone()
        return self.base_delay + self._integer(self.n, self.jitter_bounds)

    @torch.no_grad()
    def apply_push(self):
        """Update an optional horizontal push once per control tick."""
        if not self.domain.push_enabled:
            return

        self.push_wait.sub_((self.push_remaining == 0).long()).clamp_min_(0)
        begin = (self.push_wait == 0) & (self.push_remaining == 0)
        ids = torch.nonzero(begin, as_tuple=True)[0]
        if ids.numel():
            n = ids.numel()
            angle = self._uniform((n,), (-math.pi, math.pi))
            magnitude = self._uniform((n,), self.domain.push_force_range_n)
            self.push_force[ids] = torch.stack(
                (magnitude * angle.cos(), magnitude * angle.sin(), torch.zeros_like(angle)),
                dim=1,
            )
            self.push_remaining[ids] = self._integer(n, self.push_duration)

        active = self.push_remaining > 0
        forces = torch.where(active[:, None], self.push_force, 0.0)
        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=forces[:, None, :],
            torques=torch.zeros_like(forces[:, None, :]),
            body_ids=[self.base_id], is_global=True,
        )

        self.push_remaining.sub_(active.long()).clamp_min_(0)
        finished = active & (self.push_remaining == 0)
        ids = torch.nonzero(finished, as_tuple=True)[0]
        if ids.numel():
            self.push_wait[ids] = self._integer(ids.numel(), self.push_interval)
