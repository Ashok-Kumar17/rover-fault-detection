"""The adapter that lets real logs enter the pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rtad.features import make_windows
from rtad.ingest import SchemaError, attach_labels, load_csv, resample_to_grid
from rtad.signals import all_channels
from rtad.simulator import simulate


@pytest.fixture
def log_csv(tmp_path):
    frame, _ = simulate(duration_s=60.0, seed=0, fault_rate_per_min=0.0)
    path = tmp_path / "log.csv"
    frame.drop(columns=["label", "fault_mode", "recovering"]).to_csv(path, index=False)
    return path


def test_round_trip_through_csv(log_csv):
    frame = load_csv(log_csv, resample=False)
    for col in all_channels():
        assert col in frame.columns
    assert np.isfinite(frame[all_channels()].to_numpy(float)).all()


def test_loaded_log_feeds_the_windowing(log_csv):
    frame = load_csv(log_csv, resample=False)
    ws = make_windows(frame)
    assert len(ws) > 0
    assert np.isfinite(ws.features.to_numpy()).all()


def test_missing_channels_are_named_in_the_error(log_csv):
    frame = pd.read_csv(log_csv).drop(columns=["bus_voltage", "imu_gyro_z"])
    path = log_csv.parent / "partial.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(SchemaError, match="bus_voltage"):
        load_csv(path, resample=False)


def test_column_map_renames_before_validation(log_csv):
    frame = pd.read_csv(log_csv).rename(columns={"bus_voltage": "PackVoltage"})
    path = log_csv.parent / "renamed.csv"
    frame.to_csv(path, index=False)
    loaded = load_csv(path, column_map={"PackVoltage": "bus_voltage"}, resample=False)
    assert "bus_voltage" in loaded.columns


def test_resampling_produces_a_uniform_grid():
    raw = pd.DataFrame(
        {"t": [0.0, 0.031, 0.077, 0.13, 0.19], "bus_voltage": [48, 47, 47.5, 47.2, 47.1]}
    )
    grid = resample_to_grid(raw, sample_rate_hz=50.0)
    dt = np.diff(grid["t"].to_numpy())
    assert np.allclose(dt, 0.02)


def test_resampling_holds_values_forward():
    raw = pd.DataFrame({"t": [0.0, 0.1], "bus_voltage": [48.0, 42.0]})
    grid = resample_to_grid(raw, sample_rate_hz=50.0)
    assert grid["bus_voltage"].iloc[1] == pytest.approx(48.0)


def test_long_gaps_are_not_invented():
    """A silent bus is evidence; filling it would erase the dropout."""
    raw = pd.DataFrame({"t": [0.0, 5.0], "bus_voltage": [48.0, 47.0]})
    grid = resample_to_grid(raw, sample_rate_hz=50.0, max_gap_s=1.0)
    assert grid["bus_voltage"].isna().any()


def test_unsorted_timestamps_are_ordered():
    raw = pd.DataFrame({"t": [0.06, 0.0, 0.02], "bus_voltage": [3.0, 1.0, 2.0]})
    grid = resample_to_grid(raw, sample_rate_hz=50.0)
    assert grid["bus_voltage"].iloc[0] == pytest.approx(1.0)


def test_resample_requires_a_time_column():
    with pytest.raises(SchemaError):
        resample_to_grid(pd.DataFrame({"bus_voltage": [1.0, 2.0]}))


def test_attach_labels_marks_the_interval():
    frame, _ = simulate(duration_s=30.0, seed=1, fault_rate_per_min=0.0)
    bare = frame.drop(columns=["label", "fault_mode", "recovering"])
    labelled = attach_labels(bare, [(5.0, 10.0, "motor_stall")])
    inside = (labelled["t"] >= 5.0) & (labelled["t"] < 10.0)
    assert labelled.loc[inside, "label"].all()
    assert (labelled.loc[inside, "fault_mode"] == "motor_stall").all()
    assert labelled.loc[~inside, "label"].sum() == 0


def test_attach_labels_rejects_backwards_interval():
    frame, _ = simulate(duration_s=30.0, seed=2, fault_rate_per_min=0.0)
    with pytest.raises(ValueError):
        attach_labels(frame, [(10.0, 5.0, "brownout")])
