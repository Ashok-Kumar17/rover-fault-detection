"""Turn a raw telemetry stream into fixed-length feature windows.

Anomaly detectors that look at one sample at a time miss anything defined
by *change* -- a gyro bias ramp, a wheel that has stopped agreeing with its
neighbours. So the stream is cut into overlapping windows and each window
is summarised twice over:

1. Generic per-channel statistics (level, spread, trend, range).
2. Physics-derived cross-channel residuals -- the quantities a rover
   engineer would actually check, such as whether the wheel encoders agree
   with the GNSS speed, or whether one motor is drawing current out of
   step with the other three.

The second group is what lets a purely unsupervised model separate faults
that look identical on any single channel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .signals import SAMPLE_RATE_HZ, WHEEL_RADIUS_M, WHEELS, all_channels, wheel_channel

#: Channels summarised with the full statistic set. Commanded inputs are
#: excluded: they are operator intent, not sensor evidence.
_STAT_CHANNELS = tuple(c for c in all_channels() if not c.startswith("cmd_"))


def rpm_to_mps(rpm: np.ndarray | float) -> np.ndarray | float:
    """Convert wheel rpm to linear ground speed in m/s."""
    return np.asarray(rpm) / 60.0 * 2.0 * np.pi * WHEEL_RADIUS_M


def _slope(block: np.ndarray, dt: float) -> np.ndarray:
    """Least-squares slope of each column of ``block`` per second."""
    n = block.shape[0]
    t = np.arange(n) * dt
    t_centred = t - t.mean()
    denom = float((t_centred**2).sum())
    if denom == 0.0:
        return np.zeros(block.shape[1])
    return (t_centred @ (block - block.mean(axis=0))) / denom


def derived_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute per-sample physics residuals from raw telemetry.

    These encode the drivetrain's internal consistency, so a healthy rover
    sits near zero on all of them regardless of what manoeuvre it is doing.
    """
    out = pd.DataFrame(index=frame.index)

    rpm = np.column_stack([frame[wheel_channel("wheel_rpm", w)].to_numpy() for w in WHEELS])
    cur = np.column_stack([frame[wheel_channel("motor_current", w)].to_numpy() for w in WHEELS])
    tmp = np.column_stack([frame[wheel_channel("motor_temp", w)].to_numpy() for w in WHEELS])

    # Disagreement between wheels: high when one corner misbehaves.
    out["rpm_spread"] = rpm.max(axis=1) - rpm.min(axis=1)
    out["rpm_std"] = rpm.std(axis=1)
    out["current_spread"] = cur.max(axis=1) - cur.min(axis=1)
    out["current_std"] = cur.std(axis=1)
    out["temp_spread"] = tmp.max(axis=1) - tmp.min(axis=1)

    # Odometry vs GNSS: the classic slip detector.
    enc_speed = rpm_to_mps(rpm.mean(axis=1))
    out["enc_speed"] = enc_speed
    out["speed_residual"] = np.abs(enc_speed) - frame["gnss_speed"].to_numpy()

    # Commanded vs achieved: high when the rover cannot follow orders.
    out["track_error"] = frame["cmd_linear_vel"].to_numpy() - enc_speed

    # Skid-steer kinematics: yaw implied by the wheels vs the gyro.
    left = 0.5 * (rpm[:, 0] + rpm[:, 2])
    right = 0.5 * (rpm[:, 1] + rpm[:, 3])
    yaw_from_wheels = rpm_to_mps(right - left) / 0.62
    out["yaw_residual"] = yaw_from_wheels - frame["imu_gyro_z"].to_numpy()

    # Electrical: total draw and instantaneous power.
    total_current = cur.sum(axis=1)
    out["total_current"] = total_current
    out["bus_power"] = total_current * frame["bus_voltage"].to_numpy()

    # Rail sag per amp drawn; rises sharply during a brownout.
    out["volt_per_amp"] = frame["bus_voltage"].to_numpy() / np.maximum(total_current, 0.5)

    # Motion without current, or current without motion.
    out["current_per_rpm"] = total_current / np.maximum(np.abs(rpm.mean(axis=1)), 1.0)

    # Bus health: how late each frame arrived relative to the nominal period.
    out["frame_lateness"] = frame["frame_dt"].to_numpy() * SAMPLE_RATE_HZ - 1.0

    return out


@dataclass
class WindowSet:
    """Windowed features plus everything needed to score them.

    Attributes
    ----------
    features:
        One row per window.
    labels:
        1 if the window is predominantly faulty, else 0.
    modes:
        Fault mode name, or ``"nominal"``.
    ends:
        Sample index at which each window closes -- what latency scoring needs.
    valid:
        False for windows that are neither cleanly nominal nor cleanly
        faulty: those straddling a fault boundary, and those inside the
        post-fault settling tail. Scoring these either way would be
        misleading, so they are reported separately and excluded.
    """

    features: pd.DataFrame
    labels: np.ndarray
    modes: np.ndarray
    ends: np.ndarray
    valid: np.ndarray

    def __len__(self) -> int:
        return len(self.features)

    def clean(self) -> WindowSet:
        """Drop the ambiguous windows."""
        keep = self.valid
        return WindowSet(
            features=self.features.loc[keep].reset_index(drop=True),
            labels=self.labels[keep],
            modes=self.modes[keep],
            ends=self.ends[keep],
            valid=np.ones(int(keep.sum()), dtype=bool),
        )

    def nominal_features(self) -> pd.DataFrame:
        """Cleanly-nominal windows only -- the fitting set."""
        keep = self.valid & (self.labels == 0)
        return self.features.loc[keep].reset_index(drop=True)


def make_windows(
    frame: pd.DataFrame,
    window_s: float = 2.0,
    stride_s: float = 0.5,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    label_threshold: float = 0.3,
) -> WindowSet:
    """Slice telemetry into overlapping windows and summarise each one.

    Parameters
    ----------
    frame:
        Telemetry as produced by the simulator or a log adapter.
    window_s:
        Window length in seconds.
    stride_s:
        Hop between consecutive windows.
    label_threshold:
        Fraction of faulty samples above which a window counts as anomalous.
        Windows straddling a fault boundary fall below it but are not clean
        negatives either, so they are marked invalid rather than counted.
    """
    dt = 1.0 / sample_rate_hz
    win = int(round(window_s * sample_rate_hz))
    hop = int(round(stride_s * sample_rate_hz))
    if win <= 1:
        raise ValueError("window_s too small for the sample rate")
    if hop < 1:
        raise ValueError("stride_s too small for the sample rate")
    if len(frame) < win:
        raise ValueError(f"need at least {win} samples, got {len(frame)}")

    derived = derived_signals(frame)
    raw = frame[list(_STAT_CHANNELS)]
    matrix = np.column_stack([raw.to_numpy(float), derived.to_numpy(float)])
    names = list(raw.columns) + list(derived.columns)

    has_labels = "label" in frame.columns
    labels_src = frame["label"].to_numpy() if has_labels else np.zeros(len(frame), int)
    modes_src = (
        frame["fault_mode"].to_numpy()
        if "fault_mode" in frame.columns
        else np.array(["nominal"] * len(frame), dtype=object)
    )

    recovering_src = (
        frame["recovering"].to_numpy(bool)
        if "recovering" in frame.columns
        else np.zeros(len(frame), bool)
    )

    starts = range(0, len(frame) - win + 1, hop)
    rows: list[np.ndarray] = []
    labels: list[int] = []
    modes: list[str] = []
    ends: list[int] = []
    valid: list[bool] = []

    for s in starts:
        block = matrix[s : s + win]
        stats = np.concatenate(
            [
                block.mean(axis=0),
                block.std(axis=0),
                block.min(axis=0),
                block.max(axis=0),
                _slope(block, dt),
            ]
        )
        rows.append(stats)

        seg_lab = labels_src[s : s + win]
        frac = float(seg_lab.mean())
        is_pos = frac >= label_threshold
        labels.append(int(is_pos))
        seg_modes = [m for m in modes_src[s : s + win] if m != "nominal"]
        modes.append(seg_modes[len(seg_modes) // 2] if seg_modes and is_pos else "nominal")
        ends.append(s + win - 1)

        # A window is scorable only if it is unambiguously one thing:
        # either fully faulty, or free of both partial faults and settling.
        straddles = 0.0 < frac < label_threshold
        settling = bool(recovering_src[s : s + win].any())
        valid.append(is_pos or not (straddles or settling))

    suffixes = ("mean", "std", "min", "max", "slope")
    columns = [f"{n}__{sfx}" for sfx in suffixes for n in names]
    features = pd.DataFrame(np.vstack(rows), columns=columns)
    return WindowSet(
        features=features,
        labels=np.asarray(labels),
        modes=np.asarray(modes, dtype=object),
        ends=np.asarray(ends),
        valid=np.asarray(valid, dtype=bool),
    )
