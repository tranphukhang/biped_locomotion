"""Direction-specific gait settings and step-level residual action decoding.

All heights are in metres; timings are integer control ticks. A policy's
four gait outputs are tanh-normalized to [-1,1] BEFORE passing them here.
No bounds are inferred from simulation: zero bounds disable unvalidated
residuals, and the nominal profile is always available.
"""
import math
import torch

GAIT_NAMES = ('forward', 'backward', 'side-left', 'side-right', 'yaw-left', 'yaw-right')
FALLBACK_GAIT = 6
PARAMETER_FIELDS = ('gait_id', 'step_ticks', 'dsp_ticks', 'landing_gain',
                    'swing_height_target', 'first_swing_height_target')


class GaitParameterTable:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype
        if (len(cfg.gait_profiles) != 6 or len(cfg.gait_delta_bounds) != 6
                or len(cfg.gait_allowed_timing_pairs) != 6):
            raise ValueError('Expected six directional gait profiles and bounds')

        profiles = []
        bounds = []
        pairs = []
        for i, (profile, bound, allowed) in enumerate(zip(
                cfg.gait_profiles, cfg.gait_delta_bounds, cfg.gait_allowed_timing_pairs)):
            if len(profile) != 4 or len(bound) != 4 or any(len(b) != 2 for b in bound):
                raise ValueError('Invalid gait parameter dimensions')
            k, h, step, dsp = profile
            if not all(math.isfinite(float(v)) for v in profile):
                raise ValueError('Nonfinite gait profile')
            if k <= 0 or h < 0 or int(step) != step or int(dsp) != dsp or not 0 < dsp < step:
                raise ValueError('Invalid gait profile')
            step, dsp = int(step), int(dsp)
            if any(not math.isfinite(float(lo)) or not math.isfinite(float(hi))
                   or not lo <= 0 <= hi for lo, hi in bound):
                raise ValueError('Gait delta bounds must be finite and include zero')
            if any(int(v) != v for b in bound[2:] for v in b):
                raise ValueError('Timing bounds must be integer ticks')
            if k + bound[0][0] <= 0 or h + bound[1][0] < 0:
                raise ValueError('Gait bounds must preserve positive gain and nonnegative height')
            if i >= 4 and (k != 1.0 or tuple(bound[0]) != (0., 0.)):
                raise ValueError('Pure yaw has no translational landing-gain correction')
            s_lo, s_hi = step + int(bound[2][0]), step + int(bound[2][1])
            d_lo, d_hi = dsp + int(bound[3][0]), dsp + int(bound[3][1])
            valid = [(s, d) for s in range(max(2, s_lo), s_hi + 1)
                     for d in range(max(1, d_lo), min(s - 1, d_hi) + 1)]
            if allowed:
                if any(len(p) != 2 or any(int(v) != v for v in p) or tuple(p) not in valid
                       for p in allowed):
                    raise ValueError('Allowed timing pairs must be integral and within bounds')
                valid = list(dict.fromkeys(tuple(p) for p in allowed))
            if (step, dsp) not in valid:
                raise ValueError('Allowed timing pairs must include the nominal pair')
            # Deterministic tie-breaking: nominal first, then sorted valid pairs.
            valid = [(step, dsp)] + sorted(p for p in valid if p != (step, dsp))
            profiles.append((k, h, step, dsp))
            bounds.append(bound)
            pairs.append(valid)

        profiles.append((1., cfg.swing_height, cfg.default_step_ticks, cfg.default_dsp_ticks))
        bounds.append(((0., 0.), (0., 0.), (0, 0), (0, 0)))
        pairs.append([(cfg.default_step_ticks, cfg.default_dsp_ticks)])
        self.profiles = torch.tensor(profiles, dtype=self.dtype, device=self.device)
        self.bounds = torch.tensor(bounds, dtype=self.dtype, device=self.device)
        count = max(map(len, pairs))
        self.pairs = torch.zeros((7, count, 2), dtype=torch.long, device=self.device)
        self.pair_valid = torch.zeros((7, count), dtype=torch.bool, device=self.device)
        for i, valid in enumerate(pairs):
            self.pairs[i, :len(valid)] = torch.tensor(valid, dtype=torch.long, device=self.device)
            self.pair_valid[i, :len(valid)] = True

    def select(self, target, previous_id):
        """Select by the pure requested command, never the ramped velocity.

        Zero command retains the last active gait during stopping.
        Mixed commands use the old fixed profile (not part of calibration).
        """
        active = target != 0.
        pure = active.sum(dim=1) == 1
        axis = target.abs().argmax(dim=1)
        signed = target.gather(1, axis[:, None]).squeeze(1)
        index = 2 * axis + (signed < 0.).long()
        fallback = torch.full_like(index, FALLBACK_GAIT)
        if not self.cfg.use_directional_gait_profiles:
            return fallback
        return torch.where(active.any(dim=1),
                           torch.where(pure, index, fallback), previous_id)

    def propose(self, target, previous_id, action=None):
        """Uncommitted candidate; the scheduler alone latches it at a step."""
        n = target.shape[0]
        index = self.select(target, previous_id)
        nominal = self.profiles[index]
        if action is None:
            # Baseline fast path: no residual scaling, quantization or projection.
            delta = torch.zeros_like(nominal)
            timing = nominal[:, 2:].long()
        else:
            a = torch.as_tensor(action, dtype=self.dtype, device=self.device)
            if a.shape != (n, 4) or not torch.isfinite(a).all():
                raise ValueError('Expected finite normalized gait_action [num_envs,4]')
            a = a.clamp(-1., 1.)
            # No fresh action during stop or closing commands.
            a = torch.where((target != 0.).any(dim=1)[:, None], a, torch.zeros_like(a))
            bound = self.bounds[index]
            delta = torch.where(a >= 0., a * bound[:, :, 1], -a * bound[:, :, 0])
            requested_ticks = nominal[:, 2:].long() + delta[:, 2:].round().long()
            valid = self.pairs[index]
            dist = ((valid - requested_ticks[:, None, :]) ** 2).sum(dim=2)
            dist = torch.where(self.pair_valid[index], dist, torch.iinfo(torch.long).max)
            timing = valid[torch.arange(n, device=self.device), dist.argmin(dim=1)]
        k = nominal[:, 0] + delta[:, 0]
        h = nominal[:, 1] + delta[:, 1]
        # First swing is at least the configured initial clearance before applying
        # the same additive height residual.
        first_h = torch.maximum(nominal[:, 1], torch.full_like(h, self.cfg.first_swing_height)) + delta[:, 1]
        first_h = torch.where(index == FALLBACK_GAIT, torch.full_like(h, self.cfg.first_swing_height), first_h)
        return {'gait_id': index, 'step_ticks': timing[:, 0], 'dsp_ticks': timing[:, 1],
                'landing_gain': k, 'swing_height_target': h, 'first_swing_height_target': first_h}
