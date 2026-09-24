"""Metrics, especially the event-level ones that window metrics cannot express."""

from __future__ import annotations

import numpy as np
import pytest

from rtad.evaluate import EvalResult, evaluate, event_detection
from rtad.simulator import FaultEvent


def test_event_detected_when_alarm_falls_inside_span():
    events = [FaultEvent("brownout", 100, 200)]
    ends = np.array([90, 140, 190, 260])
    preds = np.array([0, 1, 0, 0])
    recall, latencies, per_mode = event_detection(events, ends, preds, sample_rate_hz=50.0)
    assert recall == 1.0
    assert latencies == [pytest.approx((140 - 100) / 50.0)]
    assert per_mode == {"brownout": 1.0}


def test_alarm_outside_the_span_does_not_count():
    events = [FaultEvent("brownout", 100, 200)]
    ends = np.array([50, 260])
    preds = np.array([1, 1])
    recall, latencies, _ = event_detection(events, ends, preds, sample_rate_hz=50.0)
    assert recall == 0.0
    assert latencies == []


def test_latency_uses_the_first_alarm_only():
    events = [FaultEvent("motor_stall", 100, 300, "fl")]
    ends = np.array([120, 160, 200])
    preds = np.array([1, 1, 1])
    _, latencies, _ = event_detection(events, ends, preds, sample_rate_hz=50.0)
    assert latencies == [pytest.approx(0.4)]


def test_per_mode_recall_splits_by_fault_type():
    events = [
        FaultEvent("brownout", 100, 200),
        FaultEvent("brownout", 400, 500),
        FaultEvent("wheel_slip", 700, 800, "fl"),
    ]
    ends = np.array([150, 450, 750])
    preds = np.array([1, 0, 1])
    recall, _, per_mode = event_detection(events, ends, preds, sample_rate_hz=50.0)
    assert recall == pytest.approx(2 / 3)
    assert per_mode["brownout"] == 0.5
    assert per_mode["wheel_slip"] == 1.0


def _evaluate(y_true, scores, y_pred, events=None, ends=None, event_preds=None):
    n = len(y_true)
    return evaluate(
        detector_name="test",
        y_true=np.asarray(y_true),
        scores=np.asarray(scores, dtype=float),
        y_pred=np.asarray(y_pred),
        events=events or [],
        window_ends=np.asarray(ends if ends is not None else np.arange(n)),
        event_preds=np.asarray(event_preds if event_preds is not None else y_pred),
        stride_s=0.5,
    )


def test_perfect_prediction_scores_one():
    res = _evaluate([0, 0, 1, 1], [0.1, 0.2, 0.9, 0.95], [0, 0, 1, 1])
    assert res.precision == 1.0
    assert res.recall == 1.0
    assert res.f1 == 1.0
    assert res.false_alarms_per_hour == 0.0


def test_all_negative_prediction_scores_zero():
    res = _evaluate([0, 1, 1], [0.1, 0.9, 0.8], [0, 0, 0])
    assert res.precision == 0.0
    assert res.recall == 0.0
    assert res.f1 == 0.0


def test_ranking_metrics_undefined_for_single_class():
    res = _evaluate([0, 0, 0], [0.1, 0.2, 0.3], [0, 0, 0])
    assert np.isnan(res.pr_auc)
    assert np.isnan(res.roc_auc)


def test_false_alarms_per_hour_conversion():
    """Two false alarms over four nominal windows at 0.5 s stride."""
    res = _evaluate([0, 0, 0, 0], [0.1] * 4, [1, 1, 0, 0])
    nominal_hours = 4 * 0.5 / 3600.0
    assert res.false_alarms_per_hour == pytest.approx(2 / nominal_hours)


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        evaluate(
            detector_name="x",
            y_true=np.array([0, 1]),
            scores=np.array([0.1]),
            y_pred=np.array([0, 1]),
            events=[],
            window_ends=np.array([0, 1]),
            event_preds=np.array([0, 1]),
            stride_s=0.5,
        )


def test_event_arrays_must_match_each_other():
    with pytest.raises(ValueError):
        evaluate(
            detector_name="x",
            y_true=np.array([0, 1]),
            scores=np.array([0.1, 0.9]),
            y_pred=np.array([0, 1]),
            events=[],
            window_ends=np.array([0, 1, 2]),
            event_preds=np.array([0, 1]),
            stride_s=0.5,
        )


def test_result_row_is_serialisable():
    res = _evaluate([0, 1], [0.1, 0.9], [0, 1])
    row = res.as_row()
    assert row["detector"] == "test"
    assert set(row) >= {"PR-AUC", "F1", "FA/hour", "event recall"}


def test_missing_latency_reported_as_none():
    res = EvalResult("d", 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, None)
    assert res.as_row()["median latency (s)"] is None
