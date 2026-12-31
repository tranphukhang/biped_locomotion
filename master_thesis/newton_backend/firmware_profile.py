"""Batched Feetech command profile for Newton-native BAM M5.

Call step once per physics tick. Native BAM's delay must remain zero.
Angles are in radians; time is in seconds.

The discrete acceleration/braking profile is adapted from Rhoban/bam v1.2.0
(bam/feetech/actuator.py, Copyright 2025 Marc Duclusaud & Gregoire Passault,
Apache-2.0).
https://github.com/Rhoban/bam/blob/v1.2.0/bam/feetech/actuator.py
"""
import math

import torch

from ..baseline.config import BaselineConfig

# Identified STS3215 7.4 V / BAM v1.2.0 M5.
FIRMWARE_MAX_VELOCITY = 5.1109355980623965  # rad/s

# Read from STS3215 ID 9: reg 41 = 0, reg 85 = 50, reg 86 = 1.
# The firmware uses 100 encoder counts/s^2 for each acceleration register unit.
# 50 * 1 * 100 * (2*pi / 4096) = 7.669903939428206 rad/s^2.
FIRMWARE_MAX_ACCELERATION = 50.0 * 100.0 * (2.0 * math.pi / 4096.0)


class FirmwareProfile:
    """Fixed command delay followed by velocity/acceleration-limited reference."""

    def __init__(self, cfg: BaselineConfig, joint_pos: torch.Tensor):
        if joint_pos.ndim != 2 or not joint_pos.is_floating_point():
            raise ValueError('joint_pos must be a floating (num_envs, num_joints) tensor')

        self.dt = float(cfg.physics_dt)
        delay = float(cfg.actuator_command_delay)
        if (not math.isfinite(self.dt) or self.dt <= 0.0
                or not math.isfinite(delay) or delay < 0.0):
            raise ValueError('Invalid timestep or delay')

        self.delay_steps = round(delay / self.dt)
        if not math.isclose(delay / self.dt, self.delay_steps,
                            abs_tol=1e-8, rel_tol=0.0):
            raise ValueError('Delay must be an integer number of physics ticks')

        self.max_step = FIRMWARE_MAX_VELOCITY * self.dt
        self.velocity_step = FIRMWARE_MAX_ACCELERATION * self.dt

        self.reference = joint_pos.detach().clone()
        self.reference_velocity = torch.zeros_like(self.reference)
        self._fifo = self.reference.unsqueeze(0).repeat(self.delay_steps, 1, 1)
        self._cursor = 0

    @torch.no_grad()
    def reset(self, joint_pos: torch.Tensor, env_ids=None):
        """Reset selected environments to their measured joint positions.

        With env_ids, joint_pos contains the selected rows in matching order.
        The internal target velocity and all queued commands are reset too.
        """
        ids = slice(None) if env_ids is None else env_ids
        self.reference[ids] = joint_pos
        self.reference_velocity[ids] = 0.0
        if self.delay_steps:
            self._fifo[:, ids, :] = joint_pos.unsqueeze(0)
        if env_ids is None:
            self._cursor = 0

    @torch.no_grad()
    def step(self, target: torch.Tensor) -> torch.Tensor:
        """Advance one physics tick and return the internal target buffer."""
        if target.shape != self.reference.shape:
            raise ValueError('Unexpected joint target shape')
        if (target.device != self.reference.device
                or target.dtype != self.reference.dtype):
            raise ValueError('Target device and dtype must match the profile state')

        delayed = self._fifo[self._cursor] if self.delay_steps else target

        # Discrete minimum-time acceleration/braking profile (BAM 1.2.0).
        # Do not clip the position directly, since that would bypass braking.
        error = delayed - self.reference
        distance = torch.abs(error) / (self.velocity_step * self.dt)
        n = torch.floor(torch.sqrt(0.25 + 2.0 * distance) - 0.5)
        speed = (distance / (n + 1.0) + n / 2.0) * self.velocity_step
        dq_wanted = (torch.sign(error) * speed).clamp(
            -FIRMWARE_MAX_VELOCITY, FIRMWARE_MAX_VELOCITY)

        self.reference_velocity.add_(
            (dq_wanted - self.reference_velocity).clamp(
                -self.velocity_step, self.velocity_step))
        self.reference.add_(self.reference_velocity * self.dt)

        if self.delay_steps:
            self._fifo[self._cursor].copy_(target)
            self._cursor = (self._cursor + 1) % self.delay_steps
        return self.reference