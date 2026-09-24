"""A physics-flavoured rover telemetry simulator with injectable faults.

Why simulate at all? Anomaly detection needs *labelled* faults to measure
precision, recall and detection latency, and real rover logs almost never
carry frame-accurate fault annotations. Simulating lets every experiment
be scored against ground truth; :mod:`rtad.ingest` documents how to swap
in real logs once you have them.

The model is deliberately simple but not trivial: a first-order drivetrain
with per-wheel slip, load-dependent current draw, a sagging power rail,
thermal build-up and an IMU whose readings follow from commanded motion
rather than being drawn independently. Faults are injected by perturbing
the state, so their downstream effects (a stalled motor heats up, a slipping
wheel spins without accelerating the chassis) fall out of the dynamics
instead of being painted on afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .signals import (
    CHANNEL_LIMITS,
    SAMPLE_RATE_HZ,
    WHEEL_RADIUS_M,
    WHEELS,
    all_channels,
    wheel_channel,
)

#: Fault modes the simulator can inject. ``nominal`` is the healthy label.
FAULT_MODES = (
    "wheel_slip",
    "motor_stall",
    "comms_dropout",
    "encoder_dropout",
    "brownout",
    "imu_bias_drift",
)


@dataclass(frozen=True)
class FaultEvent:
    """A single injected fault occupying a half-open sample range."""

    mode: str
    start: int
    end: int
    wheel: str | None = None

    def __post_init__(self) -> None:
        if self.mode not in FAULT_MODES:
            raise ValueError(f"unknown fault mode: {self.mode!r}")
        if self.end <= self.start:
            raise ValueError("fault end must be after start")

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass
class SimConfig:
    """Tunable parameters for a simulation run."""

    duration_s: float = 600.0
    sample_rate_hz: float = SAMPLE_RATE_HZ
    nominal_voltage: float = 48.0
    ambient_temp_c: float = 28.0
    #: Expected number of faults per minute of driving.
    fault_rate_per_min: float = 0.6
    fault_duration_s: tuple[float, float] = (3.0, 12.0)
    #: Seconds after a fault clears during which the rover is still settling.
    #: Motor temperature and gyro bias decay slowly, so telemetry here is
    #: genuinely off-nominal while carrying no fault label. Scoring these
    #: windows either way would be unfair, so they are excluded instead.
    recovery_s: float = 35.0
    #: Standard deviation of per-channel sensor noise.
    noise: dict[str, float] = field(
        default_factory=lambda: {
            "wheel_rpm": 1.1,
            "motor_current": 0.22,
            "motor_temp": 0.15,
            "bus_voltage": 0.09,
            "imu_accel": 0.14,
            "imu_gyro": 0.02,
            "gnss_speed": 0.08,
        }
    )

    @property
    def n_samples(self) -> int:
        return int(round(self.duration_s * self.sample_rate_hz))

    @property
    def dt(self) -> float:
        return 1.0 / self.sample_rate_hz


class RoverSimulator:
    """Generate labelled rover telemetry with injected fault events.

    Parameters
    ----------
    config:
        Simulation parameters. Defaults produce ten minutes at 50 Hz.
    seed:
        Seed for the internal random generator, so runs are reproducible.
    """

    def __init__(self, config: SimConfig | None = None, seed: int | None = None) -> None:
        self.config = config or SimConfig()
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Mission profile
    # ------------------------------------------------------------------
    def _drive_commands(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Build a piecewise mission profile of linear/angular velocity."""
        dt = self.config.dt
        lin = np.zeros(n)
        ang = np.zeros(n)

        i = 0
        while i < n:
            # Each manoeuvre lasts 4-25 s: cruise, turn, pause or reverse.
            seg = int(self.rng.uniform(4.0, 25.0) / dt)
            seg = min(seg, n - i)
            kind = self.rng.choice(
                ["cruise", "turn", "pause", "reverse"], p=[0.5, 0.25, 0.15, 0.10]
            )
            if kind == "cruise":
                lin[i : i + seg] = self.rng.uniform(0.6, 1.9)
            elif kind == "turn":
                lin[i : i + seg] = self.rng.uniform(0.2, 0.8)
                ang[i : i + seg] = self.rng.uniform(-1.1, 1.1)
            elif kind == "reverse":
                lin[i : i + seg] = -self.rng.uniform(0.3, 0.9)
            i += seg

        # Smooth the steps so the commands look like a real ramped setpoint.
        kernel = np.ones(int(0.6 / dt)) / max(int(0.6 / dt), 1)
        lin = np.convolve(lin, kernel, mode="same")
        ang = np.convolve(ang, kernel, mode="same")
        return lin, ang

    # ------------------------------------------------------------------
    # Fault scheduling
    # ------------------------------------------------------------------
    def _schedule_faults(self, n: int) -> list[FaultEvent]:
        """Randomly place non-overlapping fault events over the run."""
        cfg = self.config
        minutes = cfg.duration_s / 60.0
        n_faults = self.rng.poisson(cfg.fault_rate_per_min * minutes)
        lo, hi = cfg.fault_duration_s

        events: list[FaultEvent] = []
        occupied: list[tuple[int, int]] = []
        # Leave a warm-up margin so every fault has clean context before it.
        margin = int(8.0 * cfg.sample_rate_hz)

        for _ in range(int(n_faults)):
            for _attempt in range(40):
                dur = int(self.rng.uniform(lo, hi) * cfg.sample_rate_hz)
                start = int(self.rng.integers(margin, max(margin + 1, n - dur - margin)))
                end = start + dur
                if end >= n - margin:
                    continue
                # Keep a gap between events so each is independently scorable.
                clash = any(
                    start < o_end + margin and o_start - margin < end
                    for o_start, o_end in occupied
                )
                if clash:
                    continue
                mode = str(self.rng.choice(FAULT_MODES))
                wheel = str(self.rng.choice(WHEELS)) if mode in {
                    "wheel_slip",
                    "motor_stall",
                    "encoder_dropout",
                } else None
                events.append(FaultEvent(mode=mode, start=start, end=end, wheel=wheel))
                occupied.append((start, end))
                break

        events.sort(key=lambda e: e.start)
        return events

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def generate(self) -> tuple[pd.DataFrame, list[FaultEvent]]:
        """Simulate a run.

        Returns
        -------
        frame:
            Telemetry with one row per sample. Includes a ``t`` time column,
            a binary ``label`` column and a ``fault_mode`` string column.
        events:
            The injected faults, for event-level scoring.
        """
        cfg = self.config
        n = cfg.n_samples
        dt = cfg.dt
        rng = self.rng

        cmd_lin, cmd_ang = self._drive_commands(n)
        events = self._schedule_faults(n)

        # Per-sample fault lookup so the integration loop stays branch-light.
        fault_at: list[FaultEvent | None] = [None] * n
        for ev in events:
            for k in range(ev.start, ev.end):
                fault_at[k] = ev

        # --- state ---
        wheel_rpm = {w: 0.0 for w in WHEELS}
        motor_temp = {w: cfg.ambient_temp_c for w in WHEELS}
        chassis_speed = 0.0
        yaw_rate = 0.0
        gyro_bias = 0.0
        last_frame = {c: 0.0 for c in all_channels()}

        out = {c: np.zeros(n) for c in all_channels()}
        labels = np.zeros(n, dtype=int)
        modes = np.array(["nominal"] * n, dtype=object)

        for k in range(n):
            ev = fault_at[k]
            active = ev.mode if ev is not None else None
            progress = 0.0 if ev is None else (k - ev.start) / max(ev.duration, 1)

            # ---- commanded wheel speeds (skid steer) ----
            v, w_cmd = cmd_lin[k], cmd_ang[k]
            target_speed = {
                "fl": v - 0.5 * w_cmd,
                "rl": v - 0.5 * w_cmd,
                "fr": v + 0.5 * w_cmd,
                "rr": v + 0.5 * w_cmd,
            }

            # ---- drivetrain, one wheel at a time ----
            traction_speed = []
            for wl in WHEELS:
                tgt_rpm = target_speed[wl] / (2 * np.pi * WHEEL_RADIUS_M) * 60.0

                slipping = active == "wheel_slip" and ev.wheel == wl
                stalled = active == "motor_stall" and ev.wheel == wl

                if slipping:
                    # Lost traction: the wheel overspeeds its command.
                    tgt_rpm *= 1.0 + 1.4 * min(1.0, 3.0 * progress)
                if stalled:
                    # Mechanical jam: the wheel is dragged to a halt.
                    tgt_rpm = 0.0

                # First-order approach to the target speed.
                tau = 0.28
                wheel_rpm[wl] += (tgt_rpm - wheel_rpm[wl]) * (dt / tau)

                # Current tracks torque demand: acceleration plus rolling drag.
                accel_term = (tgt_rpm - wheel_rpm[wl]) * 0.045
                drag_term = 0.11 * abs(wheel_rpm[wl])
                current = 1.4 + abs(accel_term) + drag_term * 0.1
                if stalled:
                    # Stalled motors pull locked-rotor current.
                    current = 14.0 + 12.0 * min(1.0, 4.0 * progress)
                if slipping:
                    # A free-spinning wheel unloads and draws less.
                    current *= 0.45

                # Thermal mass heats with I^2R and cools toward ambient.
                motor_temp[wl] += dt * (
                    0.020 * current**2 - 0.045 * (motor_temp[wl] - cfg.ambient_temp_c)
                )

                reported_rpm = wheel_rpm[wl]
                if active == "encoder_dropout" and ev.wheel == wl:
                    # Sensor fails while the motor keeps turning: reads ~zero.
                    reported_rpm = rng.normal(0.0, 0.6)

                out[wheel_channel("wheel_rpm", wl)][k] = reported_rpm
                out[wheel_channel("motor_current", wl)][k] = current
                out[wheel_channel("motor_temp", wl)][k] = motor_temp[wl]

                # A slipping wheel contributes no real ground speed.
                if not slipping:
                    traction_speed.append(wheel_rpm[wl] / 60.0 * 2 * np.pi * WHEEL_RADIUS_M)

            # ---- chassis motion from the wheels that still have grip ----
            true_speed = float(np.mean(traction_speed)) if traction_speed else 0.0
            prev_speed = chassis_speed
            chassis_speed += (true_speed - chassis_speed) * (dt / 0.35)
            accel_x = (chassis_speed - prev_speed) / dt

            left = 0.5 * (wheel_rpm["fl"] + wheel_rpm["rl"])
            right = 0.5 * (wheel_rpm["fr"] + wheel_rpm["rr"])
            yaw_target = (right - left) / 60.0 * 2 * np.pi * WHEEL_RADIUS_M / 0.62
            yaw_rate += (yaw_target - yaw_rate) * (dt / 0.30)

            if active == "imu_bias_drift":
                # Slow ramp, the hardest fault to catch instantaneously.
                gyro_bias += dt * 0.055
            else:
                gyro_bias *= 0.995

            total_current = sum(out[wheel_channel("motor_current", w)][k] for w in WHEELS)
            voltage = cfg.nominal_voltage - 0.055 * total_current
            if active == "brownout":
                voltage -= 5.5 * min(1.0, 2.5 * progress)

            out["bus_voltage"][k] = voltage
            out["imu_accel_x"][k] = accel_x
            out["imu_accel_y"][k] = chassis_speed * yaw_rate
            out["imu_gyro_z"][k] = yaw_rate + gyro_bias
            out["gnss_speed"][k] = max(0.0, abs(chassis_speed))
            out["cmd_linear_vel"][k] = v
            out["cmd_angular_vel"][k] = w_cmd
            out["frame_dt"][k] = dt

            # ---- bus-level fault: frames stop arriving, values go stale ----
            if active == "comms_dropout":
                for c in all_channels():
                    if c in ("cmd_linear_vel", "cmd_angular_vel"):
                        continue
                    out[c][k] = last_frame[c]
                out["frame_dt"][k] = dt * (6.0 + 10.0 * progress)

            for c in all_channels():
                last_frame[c] = out[c][k]

            if active is not None:
                labels[k] = 1
                modes[k] = active

        # ---- sensor noise ----
        for wl in WHEELS:
            out[wheel_channel("wheel_rpm", wl)] += rng.normal(0, cfg.noise["wheel_rpm"], n)
            out[wheel_channel("motor_current", wl)] += rng.normal(0, cfg.noise["motor_current"], n)
            out[wheel_channel("motor_temp", wl)] += rng.normal(0, cfg.noise["motor_temp"], n)
        out["bus_voltage"] += rng.normal(0, cfg.noise["bus_voltage"], n)
        out["imu_accel_x"] += rng.normal(0, cfg.noise["imu_accel"], n)
        out["imu_accel_y"] += rng.normal(0, cfg.noise["imu_accel"], n)
        out["imu_gyro_z"] += rng.normal(0, cfg.noise["imu_gyro"], n)
        out["gnss_speed"] += rng.normal(0, cfg.noise["gnss_speed"], n)
        out["gnss_speed"] = np.clip(out["gnss_speed"], 0.0, None)

        frame = pd.DataFrame(out)
        for col, (lo, hi) in CHANNEL_LIMITS.items():
            frame[col] = frame[col].clip(lo, hi)

        # Mark the settling tail after each fault so scoring can skip it.
        recovering = np.zeros(n, dtype=bool)
        tail = int(round(cfg.recovery_s * cfg.sample_rate_hz))
        for ev in events:
            recovering[ev.end : min(n, ev.end + tail)] = True
        recovering &= labels == 0

        frame.insert(0, "t", np.arange(n) * dt)
        frame["label"] = labels
        frame["fault_mode"] = modes
        frame["recovering"] = recovering
        return frame, events


def simulate(
    duration_s: float = 600.0,
    seed: int | None = None,
    **kwargs: object,
) -> tuple[pd.DataFrame, list[FaultEvent]]:
    """Convenience wrapper around :class:`RoverSimulator`."""
    cfg = SimConfig(duration_s=duration_s, **kwargs)  # type: ignore[arg-type]
    return RoverSimulator(cfg, seed=seed).generate()
