"""Batched Feetech position-command profile for Newton-native BAM.

Call step once per physics tick (not once per controller tick).
Native BAM's delay must be zero. Angles are in rad; times in seconds.
"""
import math

import torch

from ..baseline.config import BaselineConfig

# Identified STS3215 7.4 V, BAM 1.2.0 M5.
FIRMWARE_MAX_VELOCITY = 5.1109355980623965  # rad/s


class FirmwareProfile:
    """Fixed command delay followed by a rate-limited internal target."""

    def __init__(self, cfg: BaselineConfig, joint_pos: torch.Tensor):
        if joint_pos.ndim != 2 or not joint_pos.is_floating_point():
            raise ValueError('joint_pos must be a floating (num_envs, num_joints) tensor')
        dt = float(cfg.physics_dt)
        delay = float(cfg.actuator_command_delay)
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(delay) or delay < 0:
            raise ValueError('Invalid timestep or delay')
        self.delay_steps = round(delay / dt)
        if not math.isclose(delay / dt, self.delay_steps, abs_tol=1e-8, rel_tol=0):
            raise ValueError('Delay must be an integer number of physics ticks')
        self.max_step = FIRMWARE_MAX_VELOCITY * dt
        self.reference = joint_pos.detach().clone()
        self._fifo = self.reference.unsqueeze(0).repeat(self.delay_steps, 1, 1)
        self._first = torch.ones_like(self.reference[:, :1], dtype=torch.bool)
        self._cursor = 0

    @torch.no_grad()
    def reset(self, joint_pos: torch.Tensor, env_ids=None):
        """Reset selected environments using current measured joint positions.

        For partial reset, joint_pos contains only the selected rows in env_ids
        order. For a full reset, pass all rows and omit env_ids.
        """
        ids = slice(None) if env_ids is None else env_ids
        self.reference[ids] = joint_pos
        self._fifo[:, ids, :] = joint_pos.unsqueeze(0)
        self._first[ids] = True
        if env_ids is None:
            self._cursor = 0

    @torch.no_grad()
    def step(self, target: torch.Tensor) -> torch.Tensor:
        """Advance one physics tick and return the internal reference buffer.

        target has shape (num_envs, num_joints), on the same device and dtype
        as joint_pos. Hold the QP-IK target across the physics substeps.
        The returned tensor is reused; clone it if retaining a history.
        """
        if target.shape != self.reference.shape:
            raise ValueError('Unexpected joint target shape')
        if target.device != self.reference.device or target.dtype != self.reference.dtype:
            raise ValueError('Target device and dtype must match the profile state')
        if self.delay_steps:
            delayed = self._fifo[self._cursor]
        else:
            delayed = target

        delta = (delayed - self.reference).clamp(-self.max_step, self.max_step)
        self.reference.add_(delta.masked_fill(self._first, 0.0))
        self._first.fill_(False)

        if self.delay_steps:
            self._fifo[self._cursor].copy_(target)
            self._cursor = (self._cursor + 1) % self.delay_steps
        return self.reference