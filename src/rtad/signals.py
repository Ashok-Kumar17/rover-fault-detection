"""Telemetry signal schema for a four-wheel skid-steer rover.

The channel list mirrors what a real rover CAN bus exposes: per-wheel
encoder and motor feedback, a shared power rail, an IMU, and a GNSS
speed fix. Keeping the schema in one place means the simulator, the
feature extractor and any real-log adapter all agree on column names.
"""

from __future__ import annotations

# Per-wheel channels are emitted once per corner.
WHEELS = ("fl", "fr", "rl", "rr")

WHEEL_CHANNELS = ("wheel_rpm", "motor_current", "motor_temp")

#: Channels that exist once per vehicle rather than once per wheel.
CHASSIS_CHANNELS = (
    "bus_voltage",
    "imu_accel_x",
    "imu_accel_y",
    "imu_gyro_z",
    "gnss_speed",
    "cmd_linear_vel",
    "cmd_angular_vel",
    "frame_dt",
)

#: Nominal sample rate of the decoded telemetry stream, in hertz.
SAMPLE_RATE_HZ = 50.0


def wheel_channel(base: str, wheel: str) -> str:
    """Return the flat column name for a per-wheel channel.

    >>> wheel_channel("wheel_rpm", "fl")
    'wheel_rpm_fl'
    """
    if base not in WHEEL_CHANNELS:
        raise ValueError(f"unknown per-wheel channel: {base!r}")
    if wheel not in WHEELS:
        raise ValueError(f"unknown wheel: {wheel!r}")
    return f"{base}_{wheel}"


def all_channels() -> list[str]:
    """Every telemetry column, in a stable order."""
    cols: list[str] = []
    for base in WHEEL_CHANNELS:
        cols.extend(wheel_channel(base, w) for w in WHEELS)
    cols.extend(CHASSIS_CHANNELS)
    return cols


#: Physical plausibility bounds, used by the simulator to clip outputs and
#: by tests to assert that generated telemetry stays in range.
CHANNEL_LIMITS: dict[str, tuple[float, float]] = {
    **{wheel_channel("wheel_rpm", w): (-200.0, 200.0) for w in WHEELS},
    **{wheel_channel("motor_current", w): (-40.0, 40.0) for w in WHEELS},
    **{wheel_channel("motor_temp", w): (-20.0, 140.0) for w in WHEELS},
    "bus_voltage": (0.0, 60.0),
    "imu_accel_x": (-30.0, 30.0),
    "imu_accel_y": (-30.0, 30.0),
    "imu_gyro_z": (-8.0, 8.0),
    "gnss_speed": (0.0, 12.0),
    "cmd_linear_vel": (-4.0, 4.0),
    "cmd_angular_vel": (-3.0, 3.0),
    "frame_dt": (0.0, 5.0),
}

#: Wheel radius in metres; converts between rpm and ground speed.
WHEEL_RADIUS_M = 0.13
