from copy import copy
import torch

from ..config import BaselineConfig
from ..gait_parameters import GaitParameterTable, PARAMETER_FIELDS
from ..reference_frame import FrameTransform
from ..velocity_command import VelocityCommand
from .contact_scheduler import ContactScheduler
from .footstep_planner import FootstepPlanner
from .swing_trajectory import SwingTrajectory
from .zmp_generator import ZMPGenerator
from .preview import predict_preview


class MotionPlanner:
    def __init__(self, cfg: BaselineConfig, home_feet,
                 num_envs: int = 1, home_yaw=None, floor_z: float = 0.0):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype

        self.scheduler = ContactScheduler(cfg, num_envs)
        self.gait_parameters = GaitParameterTable(cfg)
        self.footstep = FootstepPlanner(
            cfg, home_feet, num_envs, floor_z
        )
        self.swing = SwingTrajectory(
            cfg, home_feet, num_envs, home_yaw
        )
        self.zmp = ZMPGenerator(cfg, num_envs)

        # Nominal center of the two foot positions and body heading.
        self.center_xy = self.footstep.home_center_xy.clone()
        self.yaw = torch.zeros(
            num_envs, device=self.device, dtype=self.dtype
        )

        self.next_center_xy = self.center_xy.clone()
        self.next_yaw = self.yaw.clone()
        self._ready = False
        self.one_tick = torch.ones(
            num_envs, device=self.device, dtype=torch.long
        )

    @staticmethod
    def _copy_module(module):
        """Copy the planner state without sharing mutable tensors."""
        sim = copy(module)
        for name, value in vars(module).items():
            if torch.is_tensor(value):
                setattr(sim, name, value.clone())
        return sim

    def reset(self, env_ids=None):
        if self._ready:
            raise RuntimeError('Call advance() before reset()')

        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        self.scheduler.reset(ids)
        self.footstep.reset(ids)
        self.swing.reset(ids)
        self.zmp.reset(ids)

        self.center_xy[ids] = self.footstep.home_center_xy[ids]
        self.yaw[ids] = 0.0
        self.next_center_xy[ids] = self.center_xy[ids]
        self.next_yaw[ids] = self.yaw[ids]

    def rebase(self, change: FrameTransform, env_ids=None):
        """Change the planning frame after committing the current tick."""
        if self._ready:
            raise RuntimeError('Call advance() before rebase()')

        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = torch.as_tensor(
                env_ids, device=self.device, dtype=torch.long
            ).reshape(-1)

        if change.num_envs != ids.numel():
            raise ValueError('Invalid selected environment count')

        # Transform the latched landing, swing and ZMP state.
        self.footstep.rebase(change, ids)
        self.swing.rebase(change, ids)
        self.zmp.rebase(change, ids)

        # Transform the nominal center and heading, including the
        # already committed next values.
        self.center_xy[ids] = change.points_to_new(self.center_xy[ids])
        self.yaw[ids] = change.yaw_to_new(self.yaw[ids])
        self.next_center_xy[ids] = change.points_to_new(
            self.next_center_xy[ids]
        )
        self.next_yaw[ids] = change.yaw_to_new(self.next_yaw[ids])

        # Contact schedule, timing and command remain unchanged.

    def _preview(self, prediction_ticks, max_step_ticks,
                 velocity_preview, target, stop_requested,
                 stopped_preview, phase, feet, future_gait=None):
        """Generate future contact and foot trajectories using copied states."""

        if future_gait is None:
            nominal = self.gait_parameters.propose(target, phase['gait_id'])
            hold = (self.cfg.use_directional_gait_profiles & ~stop_requested
                    & (phase['gait_id'] == nominal['gait_id']))
            future_gait = {name: torch.where(hold, phase[name], nominal[name])
                           for name in PARAMETER_FIELDS}

        scheduler = self._copy_module(self.scheduler)
        footstep = self._copy_module(self.footstep)
        swing = self._copy_module(self.swing)

        center = self.center_xy.clone()
        yaw = self.yaw.clone()

        phase_frames = [phase]
        position_frames = [feet['feet_pos']]
        heading_frames = [feet['feet_yaw']]
        center_frames = [center]
        yaw_frames = [yaw]

        for h in range(1, prediction_ticks + 1):
            # Advance the nominal pose through one control interval.
            center, yaw = footstep.integrate_command(
                center, yaw,
                velocity_preview[:, h - 1:h + 1],
                self.one_tick
            )

            scheduler.advance()
            scheduler.update(
                target, stop_requested, stopped_preview[:, h],
                proposed_gait=future_gait
            )
            future_phase = scheduler.current()

            # Future actions are unknown; use the explicit held/nominal
            # future parameter proposal without modifying live state.
            future_landing = footstep.update(
                center, yaw,
                velocity_preview[:, h:h + max_step_ticks + 1],
                future_phase
            )
            future_feet = swing.update(future_phase, future_landing)

            phase_frames.append(future_phase)
            position_frames.append(future_feet['feet_pos'])
            heading_frames.append(future_feet['feet_yaw'])
            center_frames.append(center)
            yaw_frames.append(yaw)

        phase_preview = {
            name: torch.stack(
                [frame[name] for frame in phase_frames], dim=1
            )
            for name in phase_frames[0]
        }

        feet_pos_preview = torch.stack(position_frames, dim=1)
        feet_yaw_preview = torch.stack(heading_frames, dim=1)
        center_preview = torch.stack(center_frames, dim=1)
        yaw_preview = torch.stack(yaw_frames, dim=1)

        # ZMPGenerator.preview() starts at the already-updated tick k.
        zmp_preview = self.zmp.preview(
            phase_preview, feet_pos_preview, feet_yaw_preview
        )

        # Convert body-frame velocity references to the planning frame.
        velocity_xy_preview = FootstepPlanner.rotate_xy(
            velocity_preview[:, :prediction_ticks + 1, :2],
            yaw_preview
        )

        return {
            'phase_preview': phase_preview,
            'zmp_preview': zmp_preview,
            'velocity_xy_preview': velocity_xy_preview,
            'center_xy_preview': center_preview,
            'yaw_preview': yaw_preview,
        }

    def update(self, command: VelocityCommand, prediction_ticks: int,
               proposed_step_ticks=None, landing_correction=None,
               height_correction=None, gait_action=None):
        """Calculate references for the current control tick."""
        if self._ready:
            raise RuntimeError('Call advance() before updating again')
        if prediction_ticks < 1:
            raise ValueError('prediction_ticks must be positive')
        if command.num_envs != self.num_envs:
            raise ValueError('VelocityCommand batch size mismatch')

        target = command.target
        stop_requested, stopped = command.stop_signals()

        # 1. Propose direction-specific parameters. The scheduler alone
        # commits all four settings at the beginning of an actual step.
        if gait_action is not None and proposed_step_ticks is not None:
            raise ValueError('Use gait_action or legacy absolute step timing, not both')
        proposal = self.gait_parameters.propose(
            target, self.scheduler.gait_id, gait_action
        )
        self.scheduler.update(
            target, stop_requested, stopped, proposed_step_ticks,
            proposed_gait=proposal
        )
        phase = self.scheduler.current()

        # Future actions are not known. Hold the committed parameters for
        # repeated steps in the same walking gait. For a known command
        # change or stop, predict the next gait's nominal parameters.
        nominal_future = (proposal if gait_action is None else
                          self.gait_parameters.propose(target, phase['gait_id']))
        hold = (self.cfg.use_directional_gait_profiles
                & ~stop_requested & (phase['gait_id'] == nominal_future['gait_id']))
        future_gait = {
            name: torch.where(hold, phase[name], nominal_future[name])
            for name in PARAMETER_FIELDS
        }
        # Extend the nominal command preview enough for a step starting near
        # the end of the fixed MPC horizon, for any batched environment.
        max_step_ticks = max(
            int(phase['step_ticks'].max().item()),
            int(future_gait['step_ticks'].max().item())
        )
        velocity_preview = command.preview(
            prediction_ticks + max_step_ticks
        )

        offsets = torch.arange(prediction_ticks + 1, device=self.device)
        stopped_preview = stop_requested[:, None] & (
            command.elapsed[:, None] + offsets[None, :] >= command.ramp_ticks
        )

        # 2. Nominal and corrected landing pose.
        landing = self.footstep.update(
            self.center_xy, self.yaw,
            velocity_preview[:, :max_step_ticks + 1],
            phase, correction=landing_correction
        )

        # 3. References of both feet at k and k+1.
        feet = self.swing.update(
            phase, landing, height_correction=height_correction
        )
        feet_next = self.swing.sample(phase, offset_ticks=1)

        # 4. Reference ZMP at k.
        p_zmp = self.zmp.update(
            phase, feet['feet_pos'], feet['feet_yaw']
        )

        # 5. Future references for LIPM-MPC.
        preview = predict_preview(
            self, prediction_ticks, velocity_preview,
            stop_requested, stopped_preview, phase, future_gait
        )

        self.next_center_xy = preview['center_xy_preview'][:, 1].clone()
        self.next_yaw = preview['yaw_preview'][:, 1].clone()
        self._ready = True

        return {
            # Current contact phase and latched landing.
            'phase': phase,
            'gait_parameters': {name: phase[name] for name in PARAMETER_FIELDS},
            'landing': landing,

            # Current and next foot pose references.
            'feet_pos': feet['feet_pos'],
            'feet_yaw': feet['feet_yaw'],
            'feet_pos_ref': feet_next['feet_pos'],
            'feet_yaw_ref': feet_next['feet_yaw'],
            'swing_height': feet_next['swing_height'],

            # Nominal pose at k+1 for body reference calculation.
            'center_xy_ref': self.next_center_xy.clone(),
            'yaw_ref': self.next_yaw.clone(),

            # Current ZMP and MPC prediction sequences.
            'p_zmp_ref': p_zmp,
            **preview,
        }

    def advance(self):
        """Commit one control tick; VelocityCommand advances separately."""
        if not self._ready:
            raise RuntimeError('Call update() before advance()')

        self.center_xy = self.next_center_xy.clone()
        self.yaw = self.next_yaw.clone()
        self.scheduler.advance()
        self._ready = False