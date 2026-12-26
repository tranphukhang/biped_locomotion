"""Simulated IMU and encoder observations at the control frequency.

Isaac Lab/Newton supplies quaternions in XYZW convention.
The actor and Attitude PD share the same returned sensor sample.
"""

import math

import torch
import torch.nn.functional as F

from .config import RLConfig
from ..baseline.rotation_utils import quat_to_matrix
from ..baseline.pose_reference import PoseReference


class SensorModel:
    def __init__(self, cfg: RLConfig, num_envs: int = 1):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.cfg = cfg.sensors
        self.num_envs = num_envs
        self.device = torch.device(cfg.baseline.device)
        self.dtype = cfg.baseline.dtype
        self.dt = cfg.baseline.control_dt
        self.rows = torch.arange(num_envs, device=self.device)

        self.encoder_bias = self._zeros(num_envs, 10)
        self.gyro_bias = self._zeros(num_envs, 3)
        self.imu_alignment = self._zeros(num_envs, 3)

        self.imu_lag_range = self._lag_range(
            self.cfg.imu_delay_range_s if self.cfg.enabled else None
        )
        self.encoder_lag_range = self._lag_range(
            self.cfg.encoder_delay_range_s if self.cfg.enabled else None
        )

        self.imu_lag = torch.zeros_like(self.rows)
        self.encoder_lag = torch.zeros_like(self.rows)
        self.history_length = 1 + max(
            self.imu_lag_range[1], self.encoder_lag_range[1]
        )

        # Packet: gravity(3), gyro(3), joint position(10), velocity(10).
        self.history = self._zeros(num_envs, self.history_length, 26)
        self.history_valid = torch.zeros(
            num_envs, device=self.device, dtype=torch.bool
        )
        self.head = 0
        self.reset()

    def _zeros(self, *shape):
        return torch.zeros(*shape, device=self.device, dtype=self.dtype)

    def _indices(self, env_ids=None):
        if env_ids is None:
            return self.rows
        return torch.as_tensor(
            env_ids, device=self.device, dtype=torch.long
        ).reshape(-1)

    def _uniform(self, n, width, bounds):
        if bounds is None:
            return self._zeros(n, width)

        lo, hi = bounds
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError("Invalid sensor bias range")

        return lo + (hi - lo) * torch.rand(
            (n, width), device=self.device, dtype=self.dtype
        )

    def _lag_range(self, bounds):
        """Only integer control-tick delays are represented here."""
        if bounds is None:
            return (0, 0)

        lo, hi = bounds
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo <= hi):
            raise ValueError("Invalid sensor delay range")

        low = math.ceil(lo / self.dt - 1e-9)
        high = math.floor(hi / self.dt + 1e-9)

        if low > high:
            raise ValueError(
                "Sensor delay range must contain a control-tick multiple"
            )
        return low, high

    def _random_lag(self, n, bounds):
        lo, hi = bounds
        return torch.randint(
            lo, hi + 1, (n,), device=self.device
        )

    @torch.no_grad()
    def reset(self, env_ids=None):
        """Sample episode-constant offsets, reset selected histories."""
        ids = self._indices(env_ids)
        n = ids.numel()
        if n == 0:
            return

        if self.cfg.enabled:
            self.encoder_bias[ids] = self._uniform(
                n, 10, self.cfg.encoder_bias_range_rad
            )
            self.gyro_bias[ids] = self._uniform(
                n, 3, self.cfg.gyro_bias_range_rad_s
            )
            self.imu_alignment[ids] = self._uniform(
                n, 3, self.cfg.imu_alignment_range_rad
            )
            self.imu_lag[ids] = self._random_lag(n, self.imu_lag_range)
            self.encoder_lag[ids] = self._random_lag(
                n, self.encoder_lag_range
            )
        else:
            self.encoder_bias[ids] = 0.0
            self.gyro_bias[ids] = 0.0
            self.imu_alignment[ids] = 0.0
            self.imu_lag[ids] = 0
            self.encoder_lag[ids] = 0

        self.history_valid[ids] = False
        self.history[ids] = 0.0

    def _delayed_packet(self, packet):
        # Bootstrap each reset environment from its own first sample.
        # Never deliver a measurement from its previous episode.
        fill = torch.nonzero(~self.history_valid, as_tuple=True)[0]
        self.history[fill] = packet[fill, None, :]
        self.history_valid[fill] = True

        self.history[:, self.head] = packet
        imu_index = (self.head - self.imu_lag) % self.history_length
        encoder_index = (self.head - self.encoder_lag) % self.history_length

        imu = self.history[self.rows, imu_index, :6]
        encoder = self.history[self.rows, encoder_index, 6:]

        self.head = (self.head + 1) % self.history_length
        return imu, encoder

    @staticmethod
    def gravity_to_roll_pitch(gravity):
        """Recover ZYX roll/pitch from the gravity direction in body."""
        gx, gy, gz = gravity.unbind(dim=-1)
        roll = torch.atan2(-gy, -gz)
        pitch = torch.atan2(gx, torch.sqrt(gy.square() + gz.square()))
        return torch.stack((roll, pitch), dim=-1)

    @torch.no_grad()
    def sample(self, root_quat_xyzw, gyro_body, joint_pos, joint_vel):
        """Read one sensor packet per control tick.

        root_quat_xyzw: [N, 4], body orientation in world.
        gyro_body: [N, 3], angular velocity in body frame [rad/s].
        joint_pos, joint_vel: [N, 10], in baseline joint order.
        """
        def tensor(x):
            return torch.as_tensor(
                x, device=self.device, dtype=self.dtype
            )

        quat = tensor(root_quat_xyzw)
        gyro = tensor(gyro_body)
        q = tensor(joint_pos)
        dq = tensor(joint_vel)

        n = self.num_envs
        if quat.shape != (n, 4) or gyro.shape != (n, 3):
            raise ValueError("Invalid IMU input shapes")
        if q.shape != (n, 10) or dq.shape != (n, 10):
            raise ValueError("Invalid encoder input shapes")

        # Baseline quaternion helper accepts WXYZ.
        R = quat_to_matrix(quat[:, [3, 0, 1, 2]])
        gravity = -R[:, 2, :]

        if not self.cfg.enabled:
            # Ideal measurements: no noise, delay or quantization.
            return {
                "projected_gravity": gravity,
                "gyro": gyro.clone(),
                "roll_pitch": self.gravity_to_roll_pitch(gravity),
                "joint_pos": q.clone(),
                "joint_vel": dq.clone(),
            }

        # Fixed IMU mounting error for the episode.
        alignment = (
            PoseReference.rotation_z(self.imu_alignment[:, 2])
            @ PoseReference.rotation_yx(self.imu_alignment[:, :2])
        )
        body_to_sensor = alignment.transpose(-1, -2)
        gravity = (body_to_sensor @ gravity[..., None]).squeeze(-1)
        gyro = (body_to_sensor @ gyro[..., None]).squeeze(-1)

        # Sample noise once per control tick.
        gyro = (
            gyro + self.gyro_bias
            + self.cfg.gyro_noise_std * torch.randn_like(gyro)
        )

        gravity = F.normalize(
            gravity + self.cfg.gravity_noise_std * torch.randn_like(gravity),
            dim=-1
        )

        resolution = 2.0 * math.pi / self.cfg.encoder_counts_per_rev
        q = torch.round((q + self.encoder_bias) / resolution) * resolution
        dq = dq + self.cfg.joint_velocity_noise_std * torch.randn_like(dq)

        # Delay the complete IMU packet and encoder packet separately.
        imu, encoder = self._delayed_packet(
            torch.cat((gravity, gyro, q, dq), dim=-1)
        )
        gravity = imu[:, :3]

        return {
            "projected_gravity": gravity,
            "gyro": imu[:, 3:6],
            "roll_pitch": self.gravity_to_roll_pitch(gravity),
            "joint_pos": encoder[:, :10],
            "joint_vel": encoder[:, 10:],
        }