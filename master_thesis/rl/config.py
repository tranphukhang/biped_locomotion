"""V8 RL environment configuration (SI units).

PPO hyperparameters belong in ppo_cfg.py.
The baseline controller and robot model remain nominal.
"""

from dataclasses import dataclass, field
from math import isclose, radians

from ..baseline.config import BaselineConfig


@dataclass(frozen=True)
class RewardConfig:
    # V7 R3 reward weights (unchanged)
    velocity_weight: float = 1.5
    yaw_weight: float = 1.0
    tilt_weight: float = 0.6
    swing_weight: float = 1.0
    contact_weight: float = 0.7
    slip_weight: float = -0.3
    action_rate_weight: float = -0.2

    velocity_sigma: float = 0.03       # m/s
    yaw_sigma: float = 0.5             # rad/s
    tilt_sigma: float = radians(5.0)   # rad
    swing_sigma: float = 0.01          # m
    slip_speed_scale: float = 0.05      # m/s
    contact_force_threshold: float = 1.0  # N
    contact_grace_ticks: int = 1

    # Apply once on fall OR QP failure, not multiplied by dt
    failure_penalty: float = -3.0

    # Tilt termination (QP failure is handled separately)
    fall_tilt: float = radians(60.0)   # rad


@dataclass(frozen=True)
class DomainRandomizationConfig:
    # Sample physical parameters once per environment/episode.
    # Inertia is scaled consistently with the link mass.
    enabled: bool = False

    base_mass_scale: tuple[float, float] = (0.90, 1.10)
    leg_mass_scale: tuple[float, float] = (0.95, 1.05)
    base_com_offset_m: tuple[float, float] = (-0.003, 0.003)
    contact_friction_range: tuple[float, float] = (0.56, 1.04)
    bam_friction_scale: tuple[float, float] = (0.90, 1.10)
    armature_scale: tuple[float, float] = (0.90, 1.10)
    actuator_voltage_range_v: tuple[float, float] = (6.8, 8.4)
    actuator_delay_range_s: tuple[float, float] = (0.0025, 0.0075)

    # Initial physical joint pose only, sampled at episode reset.
    # One STS3215 encoder count = 2*pi/4096 rad.
    home_randomization_enabled: bool = False
    home_offset_counts: tuple[int, int] = (-32, 32)

    # Per-command jitter: separate from the nominal actuator FIFO.
    # Define the range from measurements before enabling.
    jitter_enabled: bool = False
    command_jitter_range_s: tuple[float, float] | None = None

    # External perturbations: interval-based, not every physics step.
    push_enabled: bool = False
    push_interval_range_s: tuple[float, float] | None = None
    push_force_range_n: tuple[float, float] | None = None
    push_duration_range_s: tuple[float, float] | None = None


@dataclass(frozen=True)
class SensorConfig:
    enabled: bool = False

    # Previous V7 simulated sensor noise assumptions, not measured RMS.
    encoder_counts_per_rev: int = 4096
    joint_velocity_noise_std: float = 0.03  # rad/s
    gyro_noise_std: float = 0.01           # rad/s
    gravity_noise_std: float = 0.0017      # projected gravity, unitless

    # Episode-constant bias and per-sample sensor latency.
    # Ranges are pending hardware characterization.
    encoder_bias_range_rad: tuple[float, float] | None = None
    gyro_bias_range_rad_s: tuple[float, float] | None = None
    imu_alignment_range_rad: tuple[float, float] | None = None
    imu_delay_range_s: tuple[float, float] | None = None
    encoder_delay_range_s: tuple[float, float] | None = None


@dataclass(frozen=True)
class TerrainConfig:
    mode: str = "flat"  # flat, slope, rough
    # Do not enable non-flat terrain until tested on V8.
    slope_range_deg: tuple[float, float] | None = None
    rough_height_range_m: tuple[float, float] | None = None


@dataclass(frozen=True)
class RLConfig:
    # Keep the previously trained RL policy on the old fixed gait contract.
    # The directional gait-action integration will be implemented separately.
    baseline: BaselineConfig = field(
        default_factory=lambda: BaselineConfig(use_directional_gait_profiles=False)
    )
    reward: RewardConfig = field(default_factory=RewardConfig)
    domain: DomainRandomizationConfig = field(
        default_factory=DomainRandomizationConfig
    )
    sensors: SensorConfig = field(default_factory=SensorConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)

    # Command scheduling: one active axis, three distinct gaits.
    episode_length_s: float = 15.0
    gait_count: int = 3
    gait_duration_s: float = 4.0
    transition_duration_s: float = 0.8   # nominal transition budget
    final_stop_duration_s: float = 1.0
    stability_window_s: float = 0.8      # diagnostic window

    vx_range: tuple[float, float] = (-0.06, 0.06)  # m/s
    vy_range: tuple[float, float] = (-0.06, 0.06)  # m/s
    wz_range: tuple[float, float] = (-1.0, 1.0)   # rad/s

    # Normalized action [-1,1], direct XY offset from planner anchor.
    action_dim: int = 2
    action_scale_xy: tuple[float, float] = (0.03, 0.03)  # m
    actor_obs_dim: int = 37
    critic_obs_dim: int = 49

    def seconds_to_ticks(self, seconds: float) -> int:
        ticks = seconds * self.baseline.control_hz
        rounded = round(ticks)
        if not isclose(ticks, rounded, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError("Duration must align with control ticks")
        return rounded

    @property
    def episode_ticks(self) -> int:
        return self.seconds_to_ticks(self.episode_length_s)

    @property
    def gait_ticks(self) -> int:
        return self.seconds_to_ticks(self.gait_duration_s)

    @property
    def transition_ticks(self) -> int:
        return self.seconds_to_ticks(self.transition_duration_s)

    @property
    def final_stop_ticks(self) -> int:
        return self.seconds_to_ticks(self.final_stop_duration_s)

    @property
    def stability_window_ticks(self) -> int:
        return self.seconds_to_ticks(self.stability_window_s)

    @property
    def tracking_window_ticks(self) -> int:
        # Nominal two-step window; rewards.py uses actual latched step lengths.
        return 2 * self.baseline.default_step_ticks

    @property
    def tracking_window_s(self) -> float:
        return self.tracking_window_ticks * self.baseline.control_dt

    def __post_init__(self):
        if not 3 <= self.gait_count <= 6:
            raise ValueError("Episode must contain 3 to 6 distinct gaits")

        total = (
            self.baseline.stand_ticks
            + self.gait_count * self.gait_ticks
            + (self.gait_count - 1) * self.transition_ticks
            + self.final_stop_ticks
        )
        if total != self.episode_ticks:
            raise ValueError("Episode length does not match gait schedule")

        if self.gait_ticks <= self.baseline.ramp_ticks:
            raise ValueError("Gait must include a constant-command interval")

        if not 0 < self.stability_window_ticks <= (
            self.gait_ticks - self.baseline.ramp_ticks
        ):
            raise ValueError("Invalid stability window")

        if self.transition_ticks < self.baseline.ramp_ticks:
            raise ValueError("Transition shorter than command ramp")

        if self.tracking_window_ticks <= 0:
            raise ValueError("Invalid tracking window")

        if self.terrain.mode not in ("flat", "slope", "rough"):
            raise ValueError("Unknown terrain mode")

        if self.terrain.mode == "slope" and self.terrain.slope_range_deg is None:
            raise ValueError("Slope range must be specified")

        if self.terrain.mode == "rough" and self.terrain.rough_height_range_m is None:
            raise ValueError("Rough height range must be specified")

        lo, hi = self.domain.home_offset_counts
        if not (isinstance(lo, int) and isinstance(hi, int) and lo <= hi):
            raise ValueError("Home offsets must be ordered integer counts")
        if self.sensors.encoder_counts_per_rev <= 0:
            raise ValueError("Encoder resolution must be positive")

        if self.domain.jitter_enabled and self.domain.command_jitter_range_s is None:
            raise ValueError("Jitter range must be specified")

        if self.domain.push_enabled and any(
            value is None
            for value in (
                self.domain.push_interval_range_s,
                self.domain.push_force_range_n,
                self.domain.push_duration_range_s,
            )
        ):
            raise ValueError("Push ranges must be specified")
