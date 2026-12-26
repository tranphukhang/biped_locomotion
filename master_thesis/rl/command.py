"""Per-environment sequence of pure-axis gait commands.

This module does not interpolate velocities or implement stopping.
VelocityCommand and ContactScheduler in baseline own those operations.
"""

import torch

from .config import RLConfig


class GaitCommand:
    GAITS = (
        "forward", "backward",
        "side-left", "side-right",
        "yaw-left", "yaw-right",
    )

    INITIAL_STAND = 0
    WALK = 1
    TRANSITION = 2
    FINAL_STOP = 3

    def __init__(self, cfg: RLConfig, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.baseline.device)
        self.dtype = cfg.baseline.dtype

        self._rows = torch.arange(num_envs, device=self.device)
        self._limits = torch.tensor(
            [
                cfg.vx_range[1], cfg.vx_range[0],
                cfg.vy_range[1], cfg.vy_range[0],
                cfg.wz_range[1], cfg.wz_range[0],
            ],
            device=self.device, dtype=self.dtype,
        )

        self.gait_ids = torch.zeros(
            (num_envs, cfg.gait_count),
            device=self.device, dtype=torch.long,
        )
        self.commands = torch.zeros(
            (num_envs, cfg.gait_count, 3),
            device=self.device, dtype=self.dtype,
        )

        self.tick = torch.zeros_like(self._rows)
        self.phase = torch.full_like(self._rows, self.INITIAL_STAND)
        self.phase_tick = torch.zeros_like(self._rows)
        self.gait_index = torch.zeros_like(self._rows)

        self.reset()

    def _indices(self, env_ids=None):
        if env_ids is None:
            return self._rows
        return torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        ).reshape(-1)

    @torch.no_grad()
    def reset(self, env_ids=None):
        """Sample distinct gaits and reset only selected environments."""
        ids = self._indices(env_ids)
        n = ids.numel()
        if n == 0:
            return

        # Uniform random order of the six gaits, without replacement.
        order = torch.rand(
            (n, len(self.GAITS)), device=self.device, dtype=self.dtype
        ).argsort(dim=1)
        gait_ids = order[:, :self.cfg.gait_count]

        # Magnitude in (0, maximum], keeping the requested sign.
        fraction = 1.0 - torch.rand(
            gait_ids.shape, device=self.device, dtype=self.dtype
        )
        speed = self._limits[gait_ids] * fraction

        # IDs 0/1 -> x, 2/3 -> y, 4/5 -> yaw.
        axis = gait_ids // 2
        cmds = torch.zeros(
            (n, self.cfg.gait_count, 3),
            device=self.device, dtype=self.dtype,
        )
        cmds.scatter_(2, axis.unsqueeze(-1), speed.unsqueeze(-1))

        self.gait_ids[ids] = gait_ids
        self.commands[ids] = cmds
        self.tick[ids] = 0
        self.phase[ids] = self.INITIAL_STAND
        self.phase_tick[ids] = 0
        self.gait_index[ids] = 0

    @torch.no_grad()
    def target(self, stand_ready):
        """Return the current velocity target [N, 3] before the control tick.

        stand_ready: scheduler is STAND AND velocity ramp has stopped.
        Repeated reads within the same tick do not advance time.
        """
        ready = torch.as_tensor(
            stand_ready, device=self.device, dtype=torch.bool
        )
        if ready.shape != (self.num_envs,):
            raise ValueError("Expected stand_ready shape [num_envs]")

        active = self.tick < self.cfg.episode_ticks

        start_first = (
            active & ready
            & (self.phase == self.INITIAL_STAND)
            & (self.phase_tick >= self.cfg.baseline.stand_ticks)
        )
        start_next = (
            active & ready
            & (self.phase == self.TRANSITION)
            & (self.phase_tick >= self.cfg.transition_ticks)
        )

        self.gait_index += start_next.to(torch.long)
        start = start_first | start_next

        self.phase[start] = self.WALK
        self.phase_tick[start] = 0

        walking = active & (self.phase == self.WALK)
        command = self.commands[self._rows, self.gait_index]
        return torch.where(
            walking[:, None], command, torch.zeros_like(command)
        )

    @torch.no_grad()
    def advance(self):
        """Advance exactly one tick after the control/physics update."""
        active = self.tick < self.cfg.episode_ticks
        self.tick += active.to(torch.long)
        self.phase_tick += active.to(torch.long)

        end_gait = (
            active & (self.phase == self.WALK)
            & (self.phase_tick >= self.cfg.gait_ticks)
        )
        last = self.gait_index == self.cfg.gait_count - 1

        self.phase[end_gait & ~last] = self.TRANSITION
        self.phase[end_gait & last] = self.FINAL_STOP
        self.phase_tick[end_gait] = 0