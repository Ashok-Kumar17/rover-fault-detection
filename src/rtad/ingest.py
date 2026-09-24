"""Load real rover logs into the schema the rest of the package expects.

Everything upstream of this module is schema-agnostic: give it a DataFrame
with the columns in :mod:`rtad.signals` and it will window, fit and score
without caring whether the rows came from a simulator or a real CAN bus.

Two practical wrinkles show up with real logs and are handled here:

* **Irregular timestamps.** Decoded CAN frames arrive per-message, not on a
  common clock, so channels must be resampled onto a fixed grid before any
  windowing makes sense.
* **Missing labels.** Real logs rarely carry frame-accurate fault
  annotations. Without them the detectors still fit and score -- only the
  evaluation metrics need labels, so they are simply absent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .signals import SAMPLE_RATE_HZ, all_channels


class SchemaError(ValueError):
    """Raised when a log cannot be mapped onto the expected channel set."""


def resample_to_grid(
    frame: pd.DataFrame,
    time_column: str = "t",
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    max_gap_s: float = 1.0,
) -> pd.DataFrame:
    """Put irregularly-timed samples onto a uniform grid.

    Values are held forward, which matches how a decoded CAN signal actually
    behaves between frames. Gaps longer than ``max_gap_s`` are left as NaN
    rather than silently invented -- a long silence is itself evidence, and
    filling it would erase exactly the dropout this package tries to detect.
    """
    if time_column not in frame.columns:
        raise SchemaError(f"no {time_column!r} column to resample against")

    t = frame[time_column].to_numpy(float)
    if not np.all(np.diff(t) >= 0):
        frame = frame.iloc[np.argsort(t)].reset_index(drop=True)
        t = frame[time_column].to_numpy(float)

    dt = 1.0 / sample_rate_hz
    grid = np.arange(t[0], t[-1] + dt, dt)
    out = pd.DataFrame({time_column: grid})

    for col in frame.columns:
        if col == time_column:
            continue
        values = frame[col].to_numpy()
        idx = np.searchsorted(t, grid, side="right") - 1
        idx = np.clip(idx, 0, len(t) - 1)
        held = values[idx]
        stale = grid - t[idx]
        held = np.where(stale > max_gap_s, np.nan, held)
        out[col] = held

    # Inter-frame arrival time, the bus-health channel.
    if "frame_dt" not in out.columns:
        arrival = np.diff(t, prepend=t[0])
        idx = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, len(t) - 1)
        out["frame_dt"] = arrival[idx]

    return out


def load_csv(
    path: str | Path,
    column_map: dict[str, str] | None = None,
    time_column: str = "t",
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    resample: bool = True,
) -> pd.DataFrame:
    """Read a decoded telemetry CSV into the package schema.

    Parameters
    ----------
    path:
        CSV with one row per decoded sample and a time column in seconds.
    column_map:
        Maps *your* column names to the schema's, e.g.
        ``{"MotorSpeed_FL": "wheel_rpm_fl"}``. Anything already named
        correctly can be left out.
    resample:
        Put the data on a uniform grid first. Leave on unless the log is
        already evenly sampled.

    Raises
    ------
    SchemaError
        If required channels are missing after mapping, listing exactly
        which ones -- a silent partial load would produce features that
        look fine and mean nothing.
    """
    frame = pd.read_csv(path)
    if column_map:
        frame = frame.rename(columns=column_map)

    if resample:
        frame = resample_to_grid(frame, time_column=time_column, sample_rate_hz=sample_rate_hz)

    missing = [c for c in all_channels() if c not in frame.columns]
    if missing:
        raise SchemaError(
            f"log is missing {len(missing)} required channels: {missing}. "
            "Pass column_map={your_name: schema_name} to map them, or see "
            "rtad.signals.all_channels() for the full list."
        )

    # Hold-forward then zero-fill: a channel that never reported at all is
    # better treated as absent-but-constant than as a stream of NaNs.
    frame[all_channels()] = frame[all_channels()].ffill().bfill()
    return frame


def attach_labels(
    frame: pd.DataFrame,
    intervals: list[tuple[float, float, str]],
    time_column: str = "t",
) -> pd.DataFrame:
    """Label a real log from a list of ``(start_s, end_s, mode)`` intervals.

    Useful when faults were logged by hand during a test campaign: the
    operator's notebook becomes ground truth the metrics can use.
    """
    out = frame.copy()
    t = out[time_column].to_numpy(float)
    labels = np.zeros(len(out), dtype=int)
    modes = np.array(["nominal"] * len(out), dtype=object)

    for start, end, mode in intervals:
        if end <= start:
            raise ValueError(f"interval end must follow start, got ({start}, {end})")
        sel = (t >= start) & (t < end)
        labels[sel] = 1
        modes[sel] = mode

    out["label"] = labels
    out["fault_mode"] = modes
    out["recovering"] = False
    return out
