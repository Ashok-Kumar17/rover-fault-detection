"""The simulator is ground truth for everything else, so it gets tested hardest."""

from __future__ import annotations

import numpy as np
import pytest

from rtad.signals import CHANNEL_LIMITS, all_channels
from rtad.simulator import FAULT_MODES, FaultEvent, RoverSimulator, SimConfig, simulate


def test_output_shape_and_columns():
    frame, _ = simulate(duration_s=30.0, seed=0)
    assert len(frame) == 1500
    for col in all_channels():
        assert col in frame.columns
    for col in ("t", "label", "fault_mode", "recovering"):
        assert col in frame.columns


def test_reproducible_given_seed():
    a, ea = simulate(duration_s=20.0, seed=42)
    b, eb = simulate(duration_s=20.0, seed=42)
    np.testing.assert_allclose(a["wheel_rpm_fl"].to_numpy(), b["wheel_rpm_fl"].to_numpy())
    assert [e.mode for e in ea] == [e.mode for e in eb]


def test_different_seeds_differ():
    a, _ = simulate(duration_s=20.0, seed=1)
    b, _ = simulate(duration_s=20.0, seed=2)
    assert not np.allclose(a["wheel_rpm_fl"].to_numpy(), b["wheel_rpm_fl"].to_numpy())


def test_all_channels_within_physical_limits():
    frame, _ = simulate(duration_s=120.0, seed=3)
    for col, (lo, hi) in CHANNEL_LIMITS.items():
        values = frame[col].to_numpy()
        assert values.min() >= lo - 1e-9, f"{col} below limit"
        assert values.max() <= hi + 1e-9, f"{col} above limit"


def test_no_nan_or_inf():
    frame, _ = simulate(duration_s=60.0, seed=4)
    assert np.isfinite(frame[all_channels()].to_numpy(float)).all()


def test_zero_fault_rate_yields_clean_run():
    frame, events = simulate(duration_s=60.0, seed=5, fault_rate_per_min=0.0)
    assert events == []
    assert frame["label"].sum() == 0
    assert not frame["recovering"].any()


def test_labels_match_event_spans():
    frame, events = simulate(duration_s=300.0, seed=6)
    for ev in events:
        assert frame["label"].iloc[ev.start : ev.end].all()
        assert (frame["fault_mode"].iloc[ev.start : ev.end] == ev.mode).all()


def test_events_do_not_overlap():
    _, events = simulate(duration_s=600.0, seed=7)
    for earlier, later in zip(events, events[1:], strict=False):
        assert earlier.end <= later.start


def test_recovering_flag_never_coincides_with_a_fault():
    frame, events = simulate(duration_s=300.0, seed=8)
    recovering = frame["recovering"].to_numpy()
    labels = frame["label"].to_numpy()
    assert not (recovering & (labels == 1)).any()
    for ev in events:
        if ev.end < len(frame) - 1:
            assert recovering[ev.end] or labels[ev.end] == 1


@pytest.mark.parametrize("mode", FAULT_MODES)
def test_each_fault_mode_is_reachable(mode):
    cfg = SimConfig(duration_s=60.0, fault_rate_per_min=0.0)
    sim = RoverSimulator(cfg, seed=9)
    wheel = "fl" if mode in {"wheel_slip", "motor_stall", "encoder_dropout"} else None
    sim._schedule_faults = lambda n: [FaultEvent(mode, 1000, 1500, wheel)]
    frame, _ = sim.generate()
    assert (frame["fault_mode"] == mode).sum() == 500


def _inject(mode, start, end, wheel=None, seed=10):
    cfg = SimConfig(duration_s=60.0, fault_rate_per_min=0.0)
    sim = RoverSimulator(cfg, seed=seed)
    sim._schedule_faults = lambda n: [FaultEvent(mode, start, end, wheel)]
    frame, _ = sim.generate()
    return frame


def test_motor_stall_raises_current_and_temperature():
    frame = _inject("motor_stall", 1200, 1800, "fl")
    nominal = frame["motor_current_fl"].iloc[:1000].mean()
    faulty = frame["motor_current_fl"].iloc[1400:1800].mean()
    assert faulty > nominal * 3
    assert frame["motor_temp_fl"].iloc[1799] > frame["motor_temp_fl"].iloc[1200] + 5


def test_comms_dropout_delays_frames():
    frame = _inject("comms_dropout", 1200, 1600, seed=11)
    assert frame["frame_dt"].iloc[1300] > frame["frame_dt"].iloc[500] * 3


def test_brownout_sags_the_rail():
    frame = _inject("brownout", 1200, 1700, seed=12)
    assert frame["bus_voltage"].iloc[1500] < frame["bus_voltage"].iloc[:1000].min() - 1.0


def test_encoder_dropout_leaves_current_untouched():
    """The tell for a dead encoder: speed reads zero but the motor still pulls."""
    frame = _inject("encoder_dropout", 1200, 1700, "fl", seed=13)
    seg = slice(1300, 1700)
    assert abs(frame["wheel_rpm_fl"].iloc[seg].mean()) < 5.0
    current = frame["motor_current_fl"]
    ratio = current.iloc[seg].mean() / current.iloc[:1000].mean()
    assert 0.6 < ratio < 1.6


def test_fault_event_validates_arguments():
    with pytest.raises(ValueError):
        FaultEvent("not_a_mode", 0, 10)
    with pytest.raises(ValueError):
        FaultEvent("brownout", 10, 10)


def test_sim_config_sample_count():
    cfg = SimConfig(duration_s=12.0, sample_rate_hz=50.0)
    assert cfg.n_samples == 600
    assert cfg.dt == pytest.approx(0.02)
