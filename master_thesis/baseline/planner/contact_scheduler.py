import torch

from ..config import BaselineConfig
from ..gait_parameters import FALLBACK_GAIT, PARAMETER_FIELDS


class ContactScheduler:
    STAND = 0
    WALK = 1
    STOPPING = 2

    def __init__(self, cfg: BaselineConfig, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        n = num_envs

        self.mode = self._full(self.STAND)
        self.step_index = self._full(-1)
        self.local_tick = self._full(0)
        self.step_ticks = self._full(cfg.default_step_ticks)
        self.dsp_ticks = self._full(cfg.default_dsp_ticks)
        self.gait_id = self._full(FALLBACK_GAIT)
        self.landing_gain = torch.ones(n, dtype=self.dtype, device=self.device)
        self.swing_height_target = torch.full_like(self.landing_gain, cfg.swing_height)
        self.first_swing_height_target = torch.full_like(self.landing_gain, cfg.first_swing_height)
        self.swing = self._full(-1)
        self.closing_remaining = self._full(0)
        self.step_finished = torch.zeros(
            n, dtype=torch.bool, device=self.device
        )

    def _full(self, value):
        return torch.full(
            (self.num_envs,), value,
            dtype=torch.long, device=self.device
        )

    def _indices(self, env_ids=None):
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        return torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        ).reshape(-1)

    def reset(self, env_ids=None):
        ids = self._indices(env_ids)
        self.mode[ids] = self.STAND
        self.step_index[ids] = -1
        self.local_tick[ids] = 0
        self.step_ticks[ids] = self.cfg.default_step_ticks
        self.dsp_ticks[ids] = self.cfg.default_dsp_ticks
        self.gait_id[ids] = FALLBACK_GAIT
        self.landing_gain[ids] = 1.
        self.swing_height_target[ids] = self.cfg.swing_height
        self.first_swing_height_target[ids] = self.cfg.first_swing_height
        self.swing[ids] = -1
        self.closing_remaining[ids] = 0
        self.step_finished[ids] = False

    def gait_update_due(self, target):
        """Mask for RL gait action before controller.step(); never true in STAND
        with zero command or during a stop request."""
        target = torch.as_tensor(target, device=self.device, dtype=self.dtype)
        if target.shape != (self.num_envs, 3):
            raise ValueError("Invalid target shape")
        return (target != 0.).any(dim=1) & (
            (self.mode == self.STAND) | (self.local_tick == 0)
        )

    def update(self, target, stop_requested, stopped,
               proposed_step_ticks=None, proposed_gait=None):
        """Process commands at the beginning of the current tick."""
        target = torch.as_tensor(
            target, device=self.device, dtype=self.dtype
        )
        stop_requested = torch.as_tensor(
            stop_requested, device=self.device, dtype=torch.bool
        )
        stopped = torch.as_tensor(
            stopped, device=self.device, dtype=torch.bool
        )

        n = self.num_envs
        if target.shape != (n, 3):
            raise ValueError("Expected target shape [num_envs, 3]")
        if stop_requested.shape != (n,) or stopped.shape != (n,):
            raise ValueError("Invalid stop signal shape")

        # Default path preserves the existing fixed-gait API (including
        # the separate legacy RL controller, which does not pass proposed_gait).
        proposed = {
            "step_ticks": self._full(self.cfg.default_step_ticks),
            "dsp_ticks": self._full(self.cfg.default_dsp_ticks),
            "gait_id": self._full(FALLBACK_GAIT),
            "landing_gain": torch.ones_like(self.landing_gain),
            "swing_height_target": torch.full_like(self.landing_gain, self.cfg.swing_height),
            "first_swing_height_target": torch.full_like(self.landing_gain, self.cfg.first_swing_height),
        }
        if proposed_gait is not None:
            if set(proposed_gait) != set(PARAMETER_FIELDS):
                raise ValueError("Invalid gait proposal fields")
            for name in PARAMETER_FIELDS:
                proposed[name] = torch.as_tensor(
                    proposed_gait[name], dtype=proposed[name].dtype, device=self.device
                )
        if proposed_step_ticks is not None:
            proposed["step_ticks"] = torch.as_tensor(
                proposed_step_ticks, device=self.device, dtype=torch.long
            )
        if any(v.shape != (n,) for v in proposed.values()):
            raise ValueError("Invalid gait proposal shape")
        if torch.any((proposed["dsp_ticks"] < 1) |
                     (proposed["step_ticks"] <= proposed["dsp_ticks"])):
            raise ValueError("Step must contain at least one DSP and one SSP tick")

        # STAND -> WALK; select the first swing foot.
        start = (self.mode == self.STAND) & ~stop_requested
        pure_left = (
            (target[:, 0] == 0.0)
            & (target[:, 1] > 0.0)
            & (target[:, 2] == 0.0)
        )
        first_swing = torch.where(
            pure_left, self._full(0), self._full(1)
        )
        self.swing = torch.where(start, first_swing, self.swing)
        self.step_index = torch.where(
            start, self._full(0), self.step_index
        )
        self.local_tick = torch.where(
            start, self._full(0), self.local_tick
        )

        # Cancel a pending stop if a new nonzero command arrives.
        resume = (self.mode == self.STOPPING) & ~stop_requested
        self.closing_remaining = torch.where(
            resume, self._full(0), self.closing_remaining
        )
        self.mode = torch.where(
            start | resume, self._full(self.WALK), self.mode
        )

        # WALK -> STOPPING while the velocity ramp decreases.
        begin_stop = (self.mode == self.WALK) & stop_requested
        self.mode = torch.where(
            begin_stop, self._full(self.STOPPING), self.mode
        )

        # Step duration is latched only at a step boundary.
        active = self.mode != self.STAND
        boundary = active & (self.local_tick == 0)
        for name in PARAMETER_FIELDS:
            setattr(self, name, torch.where(boundary, proposed[name], getattr(self, name)))

        # Begin closing steps after the zero-velocity ramp finishes.
        begin_closing = (
            (self.mode == self.STOPPING)
            & stop_requested & stopped & boundary
            & (self.closing_remaining == 0)
        )

        if self.cfg.closing_steps > 0:
            self.closing_remaining = torch.where(
                begin_closing,
                self._full(self.cfg.closing_steps),
                self.closing_remaining
            )
        else:
            self._enter_stand(begin_closing)

    def _enter_stand(self, mask):
        self.mode = torch.where(mask, self._full(self.STAND), self.mode)
        self.swing = torch.where(mask, self._full(-1), self.swing)
        self.step_index = torch.where(mask, self._full(-1), self.step_index)
        self.local_tick = torch.where(mask, self._full(0), self.local_tick)
        self.closing_remaining = torch.where(
            mask, self._full(0), self.closing_remaining
        )

    def current(self):
        """Return the current contact phase for all environments."""
        active = self.mode != self.STAND
        dsp_ticks = self.dsp_ticks
        dsp = active & (self.local_tick < dsp_ticks)
        ssp = active & ~dsp

        contacts = torch.stack([
            ~ssp | (self.swing != 0),
            ~ssp | (self.swing != 1),
        ], dim=-1)

        stance = torch.where(
            active, 1 - self.swing, self._full(-1)
        )

        swing_tick = (self.local_tick - dsp_ticks).clamp(min=0)
        progress = swing_tick.to(self.dtype) / (
            self.step_ticks - dsp_ticks
        ).to(self.dtype)

        return {
            "mode": self.mode.clone(),
            "step_index": self.step_index.clone(),
            "local_tick": self.local_tick.clone(),
            "step_ticks": self.step_ticks.clone(),
            "dsp_ticks": self.dsp_ticks.clone(),
            "ssp_ticks": self.step_ticks - self.dsp_ticks,
            "gait_id": self.gait_id.clone(),
            "landing_gain": self.landing_gain.clone(),
            "swing_height_target": self.swing_height_target.clone(),
            "first_swing_height_target": self.first_swing_height_target.clone(),
            "dsp": dsp,
            "ssp": ssp,
            "contact": contacts,
            "stance": stance,
            "swing": self.swing.clone(),
            "swing_progress": progress,
            "closing_step": active & (self.closing_remaining > 0),
            "step_finished": self.step_finished.clone(),
        }

    def advance(self):
        """Advance one control tick after controller evaluation."""
        active = self.mode != self.STAND
        next_tick = self.local_tick + active.to(torch.long)
        finished = active & (next_tick >= self.step_ticks)
        self.step_finished = finished

        # Complete an active closing step, if any.
        end_closing = finished & (self.closing_remaining > 0)
        self.closing_remaining = (
            self.closing_remaining - end_closing.to(torch.long)
        )
        final_stop = end_closing & (self.closing_remaining == 0)

        # Alternate feet at every completed walking step.
        self.swing = torch.where(finished, 1 - self.swing, self.swing)
        self.step_index = self.step_index + finished.to(torch.long)
        self.local_tick = torch.where(
            finished, self._full(0), next_tick
        )
        self._enter_stand(final_stop)

    def preview(self, num_ticks, target, stop_requested,
                stopped_preview, proposed_step_ticks=None, proposed_gait=None):
        """Predict k...k+H without modifying the committed state."""
        if num_ticks < 0:
            raise ValueError("num_ticks must be nonnegative")
        stopped_preview = torch.as_tensor(
            stopped_preview, device=self.device, dtype=torch.bool
        )
        if stopped_preview.shape != (self.num_envs, num_ticks + 1):
            raise ValueError("Invalid stopped_preview shape")

        sim = ContactScheduler(self.cfg, self.num_envs)
        for name in (
            "mode", "step_index", "local_tick", *PARAMETER_FIELDS,
            "swing", "closing_remaining", "step_finished"
        ):
            setattr(sim, name, getattr(self, name).clone())

        frames = [sim.current()]
        for h in range(1, num_ticks + 1):
            sim.advance()
            sim.update(
                target, stop_requested, stopped_preview[:, h],
                proposed_step_ticks, proposed_gait
            )
            frames.append(sim.current())

        return {
            name: torch.stack([frame[name] for frame in frames], dim=1)
            for name in frames[0]
        }