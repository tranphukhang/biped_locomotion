"""Isaac Lab DirectRLEnv for V8 model-based + residual-free XY PPO.

Isaac Lab owns the physics loop and same-step autoreset. The nominal
controller is evaluated once per 20 ms; firmware/BAM and contact sampling
run at every 0.5 ms physics substep.
"""

from dataclasses import replace
import math

import gymnasium as gym
import mujoco
import numpy as np
import torch
import warp as wp
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg

from ..baseline.config import DEFAULT_SCENE_XML
from ..baseline.kinematics import RobotKinematics
from ..baseline.rotation_utils import quat_to_matrix
from .command import GaitCommand
from .config import RLConfig
from .controller import RLController
from .observations import ObservationBuilder
from .randomization import (
    DomainRandomizer, RandomizedFirmwareProfile, sample_initial_joint_pos,
)
from .rewards import RewardModel
from .sensors import SensorModel
from .terrain import make_rl_env_cfg, configure_terrain_physics, ground_shape_id


def make_direct_env_cfg(cfg: RLConfig, device="cuda:0", num_envs=1, seed=42):
    """Reuse the verified V8 scene in the official direct workflow."""
    scene_cfg = make_rl_env_cfg(cfg, device=device, num_envs=num_envs, seed=seed)
    scene_cfg.sim.render_interval = cfg.baseline.physics_substeps
    return DirectRLEnvCfg(
        sim=scene_cfg.sim,
        scene=scene_cfg.scene,
        decimation=cfg.baseline.physics_substeps,
        episode_length_s=cfg.episode_length_s,
        observation_space=cfg.actor_obs_dim,
        state_space=cfg.critic_obs_dim,
        action_space=gym.spaces.Box(
            low=-1.0, high=1.0, shape=(cfg.action_dim,), dtype=np.float32
        ),
        seed=seed,
        compute_final_obs=False,
        ui_window_class_type=None,
    )


class FootContacts:
    """Active MJWarp floor-to-TPU contacts in left/right order."""

    def __init__(self, sim, mode, num_envs):
        backend = sim.backend_manager.backend
        self.backend = backend
        self.ground = ground_shape_id(backend.model, mode)
        self.n = num_envs
        worlds = wp.to_torch(backend.model.shape_world)
        self.device = worlds.device
        self.slots = torch.full_like(worlds, -1, dtype=torch.long)

        # Each physical foot geom belongs to exactly one environment.
        labels = backend.model.shape_label
        for side, foot in enumerate(("left", "right")):
            suffix = f"/{foot}_foot_collision/{foot}_foot_collision"
            indices = [i for i, name in enumerate(labels) if name.endswith(suffix)]
            if len(indices) != self.n:
                raise RuntimeError("Unexpected number of TPU collision shapes")
            ids = torch.tensor(indices, device=self.device)
            w = worlds[ids].long()
            if sorted(w.cpu().tolist()) != list(range(self.n)):
                raise RuntimeError("Expected one foot collision shape per world")
            self.slots[ids] = 2 * w + side

        self.rows = torch.arange(
            backend.contacts.rigid_contact_max, device=self.device
        )

    @torch.no_grad()
    def active(self):
        contact = self.backend.contacts
        a = wp.to_torch(contact.rigid_contact_shape0).long()
        b = wp.to_torch(contact.rigid_contact_shape1).long()
        count = wp.to_torch(contact.rigid_contact_count)[0]

        # Raw collision candidates can include positively separated shapes.
        # Only rows with an active solver constraint count as contact.
        efc = wp.to_torch(self.backend.solver.mjw_data.contact.efc_address)
        size = min(self.rows.numel(), efc.shape[0])
        a, b = a[:size], b[:size]
        index = torch.where(a == self.ground, b, a)
        slot = self.slots[index.clamp(0, self.slots.numel() - 1)]
        valid = (
            (self.rows[:size] < count)
            & ((a == self.ground) | (b == self.ground))
            & (index >= 0) & (index < self.slots.numel())
            & (slot >= 0) & (efc[:size, 0] >= 0)
        )
        hits = torch.zeros(self.n * 2, device=self.device, dtype=torch.long)
        hits.scatter_add_(0, slot.clamp_min(0), valid.long())
        return hits.reshape(self.n, 2) > 0


class V8RLEnv(DirectRLEnv):
    """Vectorized V8 training environment."""

    def __init__(self, env_cfg: DirectRLEnvCfg, rl_cfg: RLConfig, **kwargs):
        baseline = replace(rl_cfg.baseline, device=str(env_cfg.sim.device))
        self.rl_cfg = replace(rl_cfg, baseline=baseline)
        if env_cfg.compute_final_obs:
            raise ValueError("Use one observation preparation per control tick")
        if (env_cfg.decimation != baseline.physics_substeps
                or not math.isclose(env_cfg.sim.dt, baseline.physics_dt)
                or not math.isclose(env_cfg.episode_length_s, rl_cfg.episode_length_s)):
            raise ValueError("RL and direct environment timing must agree")

        super().__init__(env_cfg, **kwargs)
        try:
            self._initialize_v8()
        except Exception:
            self.close()
            raise

    def _initialize_v8(self):
        cfg = self.rl_cfg

        # Newton can fold decimation into a single CUDA graph. Here the
        # firmware reference MUST be updated at each physics substep.
        # Keep Isaac Lab's outer 40-iteration loop, with one Newton step each.
        self.sim.backend_manager.set_decimation(1)
        self._physics_handles_decimation = False

        self.robot = self.scene["robot"]
        if tuple(self.robot.joint_names) != RobotKinematics.JOINT_NAMES:
            raise RuntimeError("Newton joint order differs from nominal model")

        model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
        self.controller = RLController(cfg, model, self.num_envs)
        self.command = GaitCommand(cfg, self.num_envs)
        self.sensors = SensorModel(cfg, self.num_envs)
        self.observations = ObservationBuilder(cfg, self.num_envs)
        self.rewards = RewardModel(cfg, self.num_envs)

        configure_terrain_physics(cfg, self.sim)
        self.domain = DomainRandomizer(cfg, self.sim, self.robot)
        self.contacts = FootContacts(self.sim, cfg.terrain.mode, self.num_envs)

        self.home = self.robot.data.default_joint_pos.torch.clone()
        torch.testing.assert_close(
            self.home, self.controller.home_joint_positions().to(self.home),
            rtol=0.0, atol=1e-6
        )
        self.profile = self.domain.make_firmware_profile(self.home)
        self.foot_bodies = [
            self.robot.body_names.index(model.body(int(model.site_bodyid[
                model.site(name).id])).name)
            for name in RobotKinematics.FOOT_SITE_NAMES
        ]
        self.foot_local = self.home.new_tensor(
            model.site_pos[[model.site(name).id for name in RobotKinematics.FOOT_SITE_NAMES]]
        )

        self.previous_action = torch.zeros(
            (self.num_envs, cfg.action_dim), device=self.device, dtype=cfg.baseline.dtype
        )
        self._plan = None
        self._sensor_sample = None
        self._obs_cache = None
        self._substep = 0
        self._tick_result = None

    def _com(self, velocity=False):
        data = self.robot.data
        mass = data.body_mass.torch.unsqueeze(-1)
        total = mass.sum(dim=1)
        position = (mass * data.body_com_pos_w.torch).sum(dim=1) / total
        if not velocity:
            return position
        speed = (mass * data.body_com_lin_vel_w.torch).sum(dim=1) / total
        return position, speed

    def _feet(self):
        data = self.robot.data
        pos = data.body_link_pos_w.torch[:, self.foot_bodies]
        quat = data.body_link_quat_w.torch[:, self.foot_bodies]
        rot = quat_to_matrix(quat[..., [3, 0, 1, 2]])
        return pos + (rot @ self.foot_local[..., None]).squeeze(-1)

    def _normal_forces(self):
        # Magnitude of the summed normal-force vector. On flat ground,
        # this equals the vertical force used in the baseline.
        left = self.scene["left_contact"].data.net_normal_forces_w.torch[:, 0]
        right = self.scene["right_contact"].data.net_normal_forces_w.torch[:, 0]
        return torch.stack((left.norm(dim=-1), right.norm(dim=-1)), dim=-1)

    @torch.no_grad()
    def _get_observations(self):
        # Repeated reads must not advance the planner or resample noise.
        if self._obs_cache is not None:
            return self._obs_cache

        data = self.robot.data
        self._plan = self.controller.prepare(
            self.command.target(self.controller.stand_ready())
        )
        self._sensor_sample = self.sensors.sample(
            data.root_quat_w.torch, data.root_ang_vel_b.torch,
            data.joint_pos.torch, data.joint_vel.torch,
        )
        com, velocity = self._com(velocity=True)
        forces = self._normal_forces().masked_fill(
            (self.episode_length_buf == 0)[:, None], 0.0
        )
        self._obs_cache = self.observations.build(
            self._plan, self._sensor_sample, self.previous_action,
            root_pos_w=data.root_link_pos_w.torch,
            root_quat_xyzw=data.root_quat_w.torch,
            com_pos_w=com, com_vel_w=velocity,
            foot_normal_forces=forces,
            contact_friction=self.domain.contact_friction(),
            env_origins=self.scene.env_origins,
        )
        return self._obs_cache

    @torch.no_grad()
    def _pre_physics_step(self, actions):
        if self._plan is None:
            raise RuntimeError("Call reset() before the first step")

        warmup = self.command.phase == GaitCommand.INITIAL_STAND
        action = actions.to(self.previous_action).clamp(-1, 1)
        action = action.masked_fill(warmup[:, None], 0.0)

        # Warmup commands nominal home; do not let the nominal QP or PD
        # integrate measured initial pose errors during settling.
        sensor = self._sensor_sample
        out = self.controller.step(
            action,
            roll_pitch=sensor["roll_pitch"].masked_fill(warmup[:, None], 0.0),
            angular_velocity=sensor["gyro"].masked_fill(warmup[:, None], 0.0),
        )
        self._joint_target = torch.where(
            warmup[:, None], self.home, out["joint_pos_ref"].to(self.home)
        )
        self._qp_success = out["success"]
        self.rewards.begin_tick(
            out["planner"], com_pos_w=self._com(),
            root_quat_xyzw=self.robot.data.root_quat_w.torch,
            feet_pos_w=self._feet(),
            applied_action=out["applied_action"],
            previous_action=self.previous_action,
        )
        self.previous_action.copy_(out["applied_action"])

        if isinstance(self.profile, RandomizedFirmwareProfile):
            self.profile.set_command_delay(self.domain.command_delay())
        self.domain.apply_push()

        self._substep = 0
        self._plan = self._sensor_sample = self._obs_cache = None

    def _sample_substep(self):
        # For flat ground the environment origin is the floor height.
        # For generated terrain this is the nominal start-platform height.
        height = self._com()[:, 2] - self.scene.env_origins[:, 2]
        self.rewards.observe_substep(
            self.contacts.active(), self._normal_forces(),
            self.robot.data.root_quat_w.torch, height,
        )

    @torch.no_grad()
    def _apply_action(self):
        # DirectRLEnv calls this before each physics step; at entry k>0
        # the state from the previous substep has already been updated.
        if self._substep > 0:
            self._sample_substep()
        q_ref = self.profile.step(self._joint_target)
        self.robot.actuators.target_command.set_position_index(value=q_ref)
        self._substep += 1

    @torch.no_grad()
    def _get_dones(self):
        if self._substep != self.cfg.decimation:
            raise RuntimeError("Expected one firmware update per physics step")

        # The last substep has just finished. Exactly 40 samples total.
        self._sample_substep()
        self._tick_result = self.rewards.finish_tick(
            com_pos_w=self._com(),
            root_quat_xyzw=self.robot.data.root_quat_w.torch,
            feet_pos_w=self._feet(), qp_success=self._qp_success,
        )
        self.command.advance()

        terminated = self._tick_result["terminated"]
        timeout = self.episode_length_buf >= self.rl_cfg.episode_ticks
        return terminated, timeout

    def _get_rewards(self):
        return self._tick_result["reward"].to(torch.float32)

    @torch.no_grad()
    def _reset_idx(self, env_ids):
        if len(env_ids) == 0:
            return

        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)

        # An explicit full reset may discard an already prepared observation.
        # Normal per-environment autoresets always occur after step().
        if self._plan is not None:
            if ids.numel() != self.num_envs:
                raise RuntimeError("Cannot partially reset during a prepared tick")
            self.controller._prepared = None
        self._plan = self._sensor_sample = self._obs_cache = None

        super()._reset_idx(ids)
        self.domain.reset(ids)

        data = self.robot.data
        pose = data.default_root_pose.torch[ids].clone()
        pose[:, :3] += self.scene.env_origins[ids]
        home = sample_initial_joint_pos(self.rl_cfg, self.home[ids])
        limits = data.joint_pos_limits.torch[ids]
        if torch.any((home < limits[..., 0]) | (home > limits[..., 1])):
            raise ValueError("Initial home randomization exceeds joint limits")

        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(
            root_velocity=torch.zeros_like(data.default_root_vel.torch[ids]), env_ids=ids
        )
        self.robot.write_joint_position_to_sim_index(position=home, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(home), env_ids=ids)
        actuators = self.robot.actuators.target_command
        actuators.set_position_index(value=home, env_ids=ids)
        actuators.set_velocity_index(value=torch.zeros_like(home), env_ids=ids)
        actuators.set_effort_index(value=torch.zeros_like(home), env_ids=ids)

        self.profile.reset(home, ids)
        self.controller.reset(ids)
        self.command.reset(ids)
        self.sensors.reset(ids)
        self.rewards.reset(ids)
        self.previous_action[ids] = 0.0
