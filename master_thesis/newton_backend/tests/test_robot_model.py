# Run from the repository root:
# python -m master_thesis.newton_backend.tests.test_robot_model

import argparse
from types import SimpleNamespace

import mujoco
import newton
import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.sim.utils.stage import get_current_stage
from isaaclab.utils import instantiate
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from ...baseline.config import BaselineConfig, DEFAULT_SCENE_XML
from ..robot_cfg import ARMATURE, JOINT_NAMES, make_robot_cfg


def array(proxy):
    return proxy.torch.detach().cpu().numpy()


def quat_mat(q, xyzw=False):
    """Convert a quaternion to a rotation matrix using MuJoCo."""
    q = np.asarray(q, dtype=np.float64)
    if xyzw:
        q = q[[3, 0, 1, 2]]
    out = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(out, q)
    return out.reshape(3, 3)


def check(name, actual, expected, atol, rtol=0.0):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
    error = np.max(np.abs(actual - expected))
    print(f'PASS: {name:22s} max error = {error:.3e}')


def leaf(label):
    return str(label).rsplit('/', 1)[-1]


def find_unique(labels, name):
    ids = [i for i, label in enumerate(labels) if leaf(label) == name]
    assert len(ids) == 1, (name, ids)
    return ids[0]


def check_sites_and_collision(model, ref):
    flags = model.shape_flags.numpy()
    transforms = model.shape_transform.numpy()
    parents = model.shape_body.numpy()
    labels = model.shape_label

    for name in ('L6_new', 'R6_new'):
        i = find_unique(labels, name)
        sid = ref.site(name).id
        assert flags[i] & int(newton.ShapeFlags.SITE)
        assert not flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        parent = leaf(model.body_label[int(parents[i])])
        assert parent == ref.body(int(ref.site_bodyid[sid])).name
        check(name + ' local position', transforms[i, :3],
              ref.site_pos[sid], 1e-6)
        check(name + ' local rotation',
              quat_mat(transforms[i, 3:], xyzw=True),
              quat_mat(ref.site_quat[sid]), 2e-5)

    colliders = [i for i in range(model.shape_count)
                 if parents[i] >= 0
                 and flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)]
    assert len(colliders) == 2, [labels[i] for i in colliders]
    assert {leaf(model.body_label[int(parents[i])]) for i in colliders} == {
        'L5_ankle', 'R5_ankle'
    }
    print('PASS: exactly two robot colliders')


def check_model(robot, sim, cfg):
    ref = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_XML))
    data = mujoco.MjData(ref)
    mujoco.mj_resetDataKeyframe(ref, data, ref.key('home').id)
    mujoco.mj_forward(ref, data)

    assert robot.num_joints == 10
    assert robot.num_bodies == 11
    assert not robot.is_fixed_base
    assert tuple(robot.joint_names) == JOINT_NAMES
    print('PASS: 10 joints, 11 bodies, floating base, joint order')

    body_ids = [ref.body(leaf(n)).id for n in robot.body_names]
    joint_ids = [ref.joint(n).id for n in JOINT_NAMES]
    masses = array(robot.data.body_mass)[0]
    check('link masses [kg]', masses, ref.body_mass[body_ids], 1e-7)
    check('total mass [kg]', masses.sum(), mujoco.mj_getTotalmass(ref), 1e-6)
    check('link CoM [m]', array(robot.data.body_com_pos_b)[0],
          ref.body_ipos[body_ids], 1e-6)

    inertia_ref = []
    for bid in body_ids:
        R = quat_mat(ref.body_iquat[bid])
        inertia_ref.append(R @ np.diag(ref.body_inertia[bid]) @ R.T)
    actual = array(robot.data.body_inertia)[0].reshape(11, 3, 3)
    check('link inertia [kg m^2]', actual, inertia_ref, 1e-9, 1e-5)
    check('joint limits [rad]', array(robot.data.joint_pos_limits)[0],
          ref.jnt_range[joint_ids], 1e-6)
    check('joint armature [kg m^2]', array(robot.data.joint_armature)[0],
          np.full(10, ARMATURE), 1e-6)

    for name in ('main', 'ankle'):
        drive = robot.actuators[name].drive
        assert type(drive).__name__ == 'DriveBam', type(drive)
        print(f'PASS: native BAM group {name}')

    stage = get_current_stage()
    old = [str(p.GetPath()) for p in stage.Traverse()
           if p.GetTypeName() == 'MjcActuator']
    assert not old, old
    print('PASS: no imported direct MjcActuator')

    model = sim.backend_manager.backend.model
    check_sites_and_collision(model, ref)

    home = robot.data.default_joint_pos.torch.clone()
    robot.write_root_pose_to_sim_index(
        root_pose=robot.data.default_root_pose.torch.clone())
    robot.write_root_velocity_to_sim_index(
        root_velocity=robot.data.default_root_vel.torch.clone())
    robot.write_joint_position_to_sim_index(position=home)
    robot.write_joint_velocity_to_sim_index(
        velocity=torch.zeros_like(home))
    sim.forward()

    check('home joints [rad]', array(robot.data.joint_pos)[0],
          data.qpos[7:], 1e-6)

    def compare_fk(label):
        p = array(robot.data.body_link_pos_w)[0]
        q = array(robot.data.body_link_quat_w)[0]
        matrices = np.stack([quat_mat(v, xyzw=True) for v in q])
        check(label + ' position', p, data.xpos[body_ids], 2e-5)
        check(label + ' rotation', matrices,
              data.xmat[body_ids].reshape(11, 3, 3), 2e-5)

    compare_fk('home FK')

    # Small independent joint perturbations verify axis/sign consistency.
    home_mj = data.qpos.copy()
    for i, name in enumerate(JOINT_NAMES):
        target = home.clone()
        target[0, i] += 0.02
        robot.write_joint_position_to_sim_index(position=target)
        sim.forward()
        data.qpos[:] = home_mj
        data.qpos[7 + i] += 0.02
        mujoco.mj_forward(ref, data)
        compare_fk(name)

    robot.write_joint_position_to_sim_index(position=home)
    sim.forward()
    print('ALL V8 NEWTON MODEL TESTS PASSED')


def main():
    parser = argparse.ArgumentParser(description='V8 Newton model test')
    add_launcher_args(parser)
    args = parser.parse_args()

    cfg = BaselineConfig()
    sim_cfg = SimulationCfg(
        device='cuda:0',
        dt=cfg.physics_dt,
        use_newton_actuators=True,
        physics=NewtonCfg(
            num_substeps=1,
            solver_cfg=MJWarpSolverCfg(
                integrator='implicitfast',
                cone='elliptic',
                use_mujoco_contacts=True,
                njmax=128,
                nconmax=32,
            ),
        ),
    )
    scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    scene_cfg.robot = make_robot_cfg(cfg)

    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args):
        sim = SimulationContext(sim_cfg)
        scene = instantiate(scene_cfg)
        sim.reset()
        check_model(scene['robot'], sim, cfg)


if __name__ == '__main__':
    main()