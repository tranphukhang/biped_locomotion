"""V8 flat-ground simulation using Isaac Lab 3.1 / Newton MJWarp."""
from types import SimpleNamespace

import torch
from pxr import Sdf, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.spawners.from_files import spawn_ground_plane
from isaaclab.utils import instantiate
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from ..baseline.config import BaselineConfig
from .firmware_profile import FirmwareProfile
from .robot_cfg import make_robot_cfg

GROUND_PATH = "/World/Ground"


def make_env_cfg(cfg: BaselineConfig, device="cuda:0", num_envs=1):
    sim = SimulationCfg(
        device=device, dt=cfg.physics_dt, gravity=(0.0, 0.0, -cfg.gravity),
        use_newton_actuators=True,
        physics=NewtonCfg(num_substeps=1, solver_cfg=MJWarpSolverCfg(
            solver="newton", integrator="implicitfast", cone="elliptic",
            iterations=100, ls_iterations=50, tolerance=1e-10, impratio=1.0,
            use_mujoco_contacts=True, enable_multiccd=False,
            njmax=128, nconmax=32)),
    )
    scene = InteractiveSceneCfg(num_envs=num_envs, env_spacing=1.0)
    scene.ground = AssetBaseCfg(
        prim_path=GROUND_PATH,
        spawn=sim_utils.GroundPlaneCfg(
            func=spawn_v8_ground,
            size=(10.0, 10.0),
            color=(0.8, 0.9, 1.0),
            physics_material=sim_utils.RigidBodyMaterialBaseCfg(
                static_friction=0.8, dynamic_friction=0.8, restitution=0.0),
        ),
    )
    scene.robot = make_robot_cfg(cfg)
    scene.left_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/L1_hip_yaw/L2_hip_roll/L3_hip_pitch/L4_knee/L5_ankle",
    )
    scene.right_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link/R1_hip_yaw/R2_hip_roll/R3_hip_pitch/R4_knee/R5_ankle",
    )
    scene.light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )
    return SimpleNamespace(sim=sim, scene=scene)


def spawn_v8_ground(prim_path, cfg, *args, **kwargs):
    """Spawn the stock visual ground and author contact parameters before cloning."""
    ground = spawn_ground_plane(prim_path, cfg, *args, **kwargs)
    planes = [p for p in Usd.PrimRange(ground)
              if p.IsA(UsdGeom.Plane) and p.HasAPI(UsdPhysics.CollisionAPI)]
    if len(planes) != 1:
        raise RuntimeError("Expected exactly one physical ground plane")
    plane = planes[0]
    plane.AddAppliedSchema("MjcCollisionAPI")
    for name, kind, value in (
        ("mjc:priority", Sdf.ValueTypeNames.Int, 1),
        ("mjc:condim", Sdf.ValueTypeNames.Int, 3),
        ("mjc:solref", Sdf.ValueTypeNames.DoubleArray, [0.02, 1.0]),
        ("mjc:solimp", Sdf.ValueTypeNames.DoubleArray, [0.9, 0.95, 0.001, 0.5, 2.0]),
    ):
        plane.CreateAttribute(name, kind).Set(value)
    return ground


class V8Environment:
    """Physics and measured state only; independent of the walking controller."""

    def __init__(self, cfg: BaselineConfig, env_cfg):
        self.cfg = cfg
        self.sim = SimulationContext(env_cfg.sim)
        self.scene = instantiate(env_cfg.scene)
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.home = self.robot.data.default_joint_pos.torch.clone()
        self.profile = FirmwareProfile(cfg, self.home)
        self.reset()

    @torch.no_grad()
    def reset(self):
        robot = self.robot
        pose = robot.data.default_root_pose.torch.clone()
        pose[:, :3] += self.scene.env_origins
        robot.write_root_pose_to_sim_index(root_pose=pose)
        robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch.clone())
        robot.write_joint_position_to_sim_index(position=self.home)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(self.home))
        self.scene.reset()
        robot.actuators.target_command.set_velocity_index(value=torch.zeros_like(self.home))
        robot.actuators.target_command.set_effort_index(value=torch.zeros_like(self.home))
        self.sim.forward()
        self.profile.reset(robot.data.joint_pos.torch.clone())

    @torch.no_grad()
    def step(self, target, render=False):
        """Advance one 50-Hz control interval with a held joint target."""
        target = target.to(device=self.home.device, dtype=self.home.dtype)
        for _ in range(self.cfg.physics_substeps):
            q_ref = self.profile.step(target)
            self.robot.actuators.target_command.set_position_index(value=q_ref)
            self.robot.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(self.cfg.physics_dt)
        if render:
            self.sim.render()

    def foot_normal_forces(self):
        """Normal force along world Z, ordered left then right."""
        left = self.scene["left_contact"].data.net_normal_forces_w.torch[:, 0, 2]
        right = self.scene["right_contact"].data.net_normal_forces_w.torch[:, 0, 2]
        return torch.stack((left, right), dim=-1)

    def com(self):
        """Mass-weighted world CoM position and velocity."""
        data = self.robot.data
        masses = data.body_mass.torch.unsqueeze(-1)
        return ((masses * data.body_com_pos_w.torch).sum(dim=1) / masses.sum(dim=1),
                (masses * data.body_com_lin_vel_w.torch).sum(dim=1) / masses.sum(dim=1))