from pathlib import Path
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import BamActuatorCfg, BamMotorCfg
from isaaclab.assets import ArticulationCfg

from ..baseline.config import BaselineConfig, DEFAULT_SCENE_XML
from ..baseline.kinematics import RobotKinematics


REPO_ROOT = Path(__file__).resolve().parents[2]
USD_PATH = (
    REPO_ROOT / 'usd_assets' / 'open_duck_mini_v8'
    / 'open_duck_mini_v8.usda'
)

JOINT_NAMES = RobotKinematics.JOINT_NAMES
ANKLE_NAMES = ('L_ankle', 'R_ankle')
MAIN_NAMES = tuple(n for n in JOINT_NAMES if n not in ANKLE_NAMES)

# Feetech STS3215 7.4 V, BAM v1.2.0, M5 identification.
# https://github.com/Rhoban/bam/blob/v1.2.0/bam/params/feetech_sts3215_7_4V/m5.json
KT = 1.2717402321162192             # [Nm/A]
RESISTANCE = 2.74580169718352       # [Ohm]
ARMATURE = 0.02160563221423854      # [kg m^2]
MAX_PWM = 0.97
ERROR_GAIN = 0.166 * 1.1558830785746244
FIRMWARE_MAX_VELOCITY = 5.1109355980623965  # [rad/s]


def read_home():
    """Read the original V8 home configuration from MJCF."""
    root = ET.parse(DEFAULT_SCENE_XML).getroot()
    key = root.find("./keyframe/key[@name='home']")
    if key is None:
        raise ValueError('Missing V8 home keyframe')

    q = tuple(map(float, key.attrib['qpos'].split()))
    if len(q) != 17:
        raise ValueError('Expected V8 home with 17 qpos')

    # MuJoCo quaternion: WXYZ; Isaac Lab 3.1: XYZW.
    pos = q[:3]
    rot = (q[4], q[5], q[6], q[3])
    joint_pos = dict(zip(JOINT_NAMES, q[7:]))
    return pos, rot, joint_pos


def make_motor_cfg():
    """Return identified M5 motor and gearbox coefficients."""
    return BamMotorCfg(
        model='m5',
        kt=KT,
        resistance=RESISTANCE,
        error_gain=ERROR_GAIN,
        max_pwm=MAX_PWM,
        max_current=0.0,
        friction_base=0.05286249893910219,
        friction_viscous=0.02875750675061869,
        friction_stribeck=7.453456393946817e-09,
        dtheta_stribeck=0.3714206936630544,
        alpha=9.999957365013934,
        load_friction_motor=0.03890079636876726,
        load_friction_external=0.24078091046614414,
        load_friction_motor_stribeck=1.103364634592961e-08,
        load_friction_external_stribeck=0.14920078266091807,
    )


def make_actuator_cfg(cfg, joint_names, kp_fw):
    """Configure one Newton-native BAM servo group."""
    delay_steps = int(round(
        cfg.actuator_command_delay / cfg.physics_dt
    ))
    torque_limit = KT * cfg.bam_voltage * MAX_PWM / RESISTANCE

    return BamActuatorCfg(
        joint_names_expr=list(joint_names),
        motor=make_motor_cfg(),
        armature=ARMATURE,
        kp_fw=kp_fw,
        vin=cfg.bam_voltage,
        vin_drop_gain_range=(0.0, 0.0),
        min_delay=delay_steps,
        max_delay=delay_steps,
        actuator_effort_limit=torque_limit,
        joint_effort_limit=torque_limit,
        stiff_frictionloss=False,
    )


def make_robot_cfg(cfg=None, prim_path='{ENV_REGEX_NS}/Robot'):
    """Build V8 articulation configuration for Newton MJWarp."""
    cfg = BaselineConfig() if cfg is None else cfg
    pos, rot, joint_pos = read_home()

    if not USD_PATH.is_file():
        raise FileNotFoundError(USD_PATH)

    return ArticulationCfg(
        prim_path=prim_path,
        articulation_root_prim_path='/Geometry/base_link',
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(USD_PATH),
            variants={'Physics': 'physics'},
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=pos,
            rot=rot,
            joint_pos=joint_pos,
            joint_vel={'.*': 0.0},
        ),
        joint_ordering=JOINT_NAMES,
        soft_joint_pos_limit_factor=1.0,
        actuators={
            'main': make_actuator_cfg(
                cfg, MAIN_NAMES, cfg.bam_kp_main
            ),
            'ankle': make_actuator_cfg(
                cfg, ANKLE_NAMES, cfg.bam_kp_ankle
            ),
        },
    )