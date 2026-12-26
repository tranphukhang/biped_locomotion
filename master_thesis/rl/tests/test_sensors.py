# Run: python -m master_thesis.rl.tests.test_sensors

from dataclasses import replace
import math

import torch

from master_thesis.baseline.pose_reference import PoseReference
from master_thesis.baseline.rotation_utils import matrix_to_quat
from master_thesis.rl.config import RLConfig, SensorConfig
from master_thesis.rl.sensors import SensorModel


def check(a, b):
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def main():
    torch.manual_seed(42)
    cfg = RLConfig()
    dtype = cfg.baseline.dtype

    rp = torch.tensor([[0.2, -0.3], [-0.1, 0.25]], dtype=dtype)
    yaw = torch.tensor([1.2, -2.1], dtype=dtype)
    R = PoseReference.rotation_z(yaw) @ PoseReference.rotation_yx(rp)
    quat = matrix_to_quat(R)[:, [1, 2, 3, 0]]
    gyro = torch.randn((2, 3), dtype=dtype)
    q = torch.randn((2, 10), dtype=dtype)
    dq = torch.randn_like(q)

    model = SensorModel(cfg, 2)
    out = model.sample(quat, gyro, q, dq)

    check(out["projected_gravity"], -R[:, 2, :])
    check(out["roll_pitch"], rp)
    check(out["gyro"], gyro)
    check(out["joint_pos"], q)
    check(out["joint_vel"], dq)

    print("PASS: ideal sensor, XYZW conversion and ZYX roll/pitch")

    noise = SensorModel(replace(cfg, sensors=SensorConfig(enabled=True)), 2)
    a = noise.sample(quat, gyro, q, dq)
    b = noise.sample(quat, gyro, q, dq)

    assert not torch.equal(a["gyro"], b["gyro"])
    assert not torch.equal(a["joint_vel"], b["joint_vel"])
    check(a["projected_gravity"].norm(dim=1), torch.ones(2, dtype=dtype))

    resolution = 2.0 * math.pi / cfg.sensors.encoder_counts_per_rev
    check(a["joint_pos"], torch.round(q / resolution) * resolution)
    print("PASS: per-tick noise, unit gravity and encoder quantization")

    # Pure fixed latency: IMU=1 tick and encoder=2 ticks.
    delay_cfg = replace(
        cfg, sensors=SensorConfig(
            enabled=True,
            gyro_noise_std=0.0,
            gravity_noise_std=0.0,
            joint_velocity_noise_std=0.0,
            imu_delay_range_s=(0.02, 0.02),
            encoder_delay_range_s=(0.04, 0.04),
        )
    )
    model = SensorModel(delay_cfg, 2)
    identity = torch.tensor([[0., 0., 0., 1.]] * 2, dtype=dtype)

    for k in range(4):
        omega = torch.full((2, 3), float(k), dtype=dtype)
        position = torch.full((2, 10), k * resolution, dtype=dtype)
        speed = torch.full((2, 10), float(k), dtype=dtype)
        out = model.sample(identity, omega, position, speed)

        check(out["gyro"], torch.full_like(omega, max(0, k - 1)))
        check(
            out["joint_pos"],
            torch.full_like(position, max(0, k - 2) * resolution),
        )
        check(
            out["joint_vel"],
            torch.full_like(speed, max(0, k - 2)),
        )

    print("PASS: independent IMU and encoder delays")

    # First sample of reset environment must not be stale.
    model.reset([0])
    omega = torch.full((2, 3), 4.0, dtype=dtype)
    position = torch.full((2, 10), 4 * resolution, dtype=dtype)
    speed = torch.full_like(position, 4.0)

    out = model.sample(identity, omega, position, speed)
    check(out["gyro"][0], omega[0])
    check(out["joint_pos"][0], position[0])
    check(out["gyro"][1], torch.full_like(omega[1], 3.0))
    check(out["joint_pos"][1], torch.full_like(position[1], 2 * resolution))

    print("PASS: independent history reset")

    bias_cfg = replace(
        cfg, sensors=SensorConfig(
            enabled=True, gyro_noise_std=0.0,
            gravity_noise_std=0.0, joint_velocity_noise_std=0.0,
            encoder_bias_range_rad=(-0.01, 0.01),
            gyro_bias_range_rad_s=(-0.02, 0.02),
            imu_alignment_range_rad=(-0.01, 0.01),
        )
    )
    model = SensorModel(bias_cfg, 2)
    old_encoder = model.encoder_bias.clone()
    old_gyro = model.gyro_bias.clone()
    old_align = model.imu_alignment.clone()
    a = model.sample(quat, gyro, q, dq)
    b = model.sample(quat, gyro, q, dq)
    check(a["gyro"], b["gyro"])
    check(a["joint_pos"], b["joint_pos"])
    check(a["projected_gravity"], b["projected_gravity"])

    model.reset([0])
    check(model.encoder_bias[1], old_encoder[1])
    check(model.gyro_bias[1], old_gyro[1])
    check(model.imu_alignment[1], old_align[1])

    print("PASS: episode-constant bias and mounting error")
    print("ALL SENSOR TESTS PASSED")


if __name__ == "__main__":
    main()