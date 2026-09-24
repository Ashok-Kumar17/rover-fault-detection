"""Windowing and the physics residuals it is built on."""

from __future__ import annotations

import numpy as np
import pytest

from rtad.features import derived_signals, make_windows, rpm_to_mps
from rtad.simulator import FaultEvent, RoverSimulator, SimConfig, simulate


def test_window_count_and_width():
    frame, _ = simulate(duration_s=60.0, seed=0, fault_rate_per_min=0.0)
    ws = make_windows(frame, window_s=2.0, stride_s=0.5)
    expected = (len(frame) - 100) // 25 + 1
    assert len(ws) == expected
    assert ws.features.shape[1] == len(ws.features.columns)


def test_all_five_statistics_present_per_channel():
    frame, _ = simulate(duration_s=30.0, seed=1, fault_rate_per_min=0.0)
    ws = make_windows(frame)
    for suffix in ("mean", "std", "min", "max", "slope"):
        assert any(c.endswith(f"__{suffix}") for c in ws.features.columns)


def test_features_are_finite():
    frame, _ = simulate(duration_s=120.0, seed=2)
    ws = make_windows(frame)
    assert np.isfinite(ws.features.to_numpy()).all()


def test_clean_run_is_entirely_nominal_and_valid():
    frame, _ = simulate(duration_s=120.0, seed=3, fault_rate_per_min=0.0)
    ws = make_windows(frame)
    assert ws.labels.sum() == 0
    assert ws.valid.all()
    assert len(ws.nominal_features()) == len(ws)


def test_boundary_windows_are_marked_invalid():
    """A window half-covering a fault is neither a clean positive nor negative."""
    frame, _ = simulate(duration_s=300.0, seed=4)
    ws = make_windows(frame)
    assert not ws.valid.all(), "expected some ambiguous windows near fault edges"
    # Everything labelled positive stays scorable.
    assert ws.valid[ws.labels == 1].all()


def test_clean_drops_only_invalid_windows():
    frame, _ = simulate(duration_s=300.0, seed=5)
    ws = make_windows(frame)
    cleaned = ws.clean()
    assert len(cleaned) == int(ws.valid.sum())
    assert cleaned.valid.all()
    np.testing.assert_array_equal(cleaned.labels, ws.labels[ws.valid])


def test_window_ends_are_monotonic_and_in_range():
    frame, _ = simulate(duration_s=60.0, seed=6)
    ws = make_windows(frame)
    assert np.all(np.diff(ws.ends) > 0)
    assert ws.ends.max() < len(frame)


def test_rejects_too_short_input():
    frame, _ = simulate(duration_s=60.0, seed=7, fault_rate_per_min=0.0)
    with pytest.raises(ValueError):
        make_windows(frame.iloc[:10])


def test_rejects_degenerate_window_arguments():
    frame, _ = simulate(duration_s=60.0, seed=8, fault_rate_per_min=0.0)
    with pytest.raises(ValueError):
        make_windows(frame, window_s=0.001)


def test_rpm_conversion_round_trip():
    assert rpm_to_mps(0.0) == pytest.approx(0.0)
    # One revolution per second is one circumference per second.
    assert rpm_to_mps(60.0) == pytest.approx(2 * np.pi * 0.13, rel=1e-9)


def test_derived_residuals_near_zero_on_healthy_driving():
    """A healthy rover is internally consistent, whatever manoeuvre it does."""
    frame, _ = simulate(duration_s=180.0, seed=9, fault_rate_per_min=0.0)
    d = derived_signals(frame)
    assert abs(d["speed_residual"].mean()) < 0.1
    assert abs(d["yaw_residual"].mean()) < 0.1
    assert d["rpm_spread"].median() < 40.0


def test_slip_breaks_the_encoder_gnss_agreement():
    cfg = SimConfig(duration_s=60.0, fault_rate_per_min=0.0)
    sim = RoverSimulator(cfg, seed=10)
    sim._schedule_faults = lambda n: [FaultEvent("wheel_slip", 1200, 1800, "fl")]
    frame, _ = sim.generate()
    d = derived_signals(frame)
    resid = d["speed_residual"]
    assert resid.iloc[1400:1800].mean() > resid.iloc[:1000].mean() + 0.05


def test_windowset_length_matches_arrays():
    frame, _ = simulate(duration_s=60.0, seed=11)
    ws = make_windows(frame)
    assert len(ws) == len(ws.labels) == len(ws.modes) == len(ws.ends) == len(ws.valid)


def test_works_without_label_columns():
    """Real logs arrive unlabelled; windowing must still work."""
    frame, _ = simulate(duration_s=60.0, seed=12, fault_rate_per_min=0.0)
    bare = frame.drop(columns=["label", "fault_mode", "recovering"])
    ws = make_windows(bare)
    assert ws.labels.sum() == 0
    assert ws.valid.all()
