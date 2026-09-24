"""Detector contract, plus the invariants each model must satisfy."""

from __future__ import annotations

import numpy as np
import pytest

from rtad.features import make_windows
from rtad.models import (
    DETECTORS,
    IsolationForestDetector,
    MLPAutoencoderDetector,
    PCAResidualDetector,
    PhysicsRuleDetector,
)
from rtad.simulator import simulate


@pytest.fixture(scope="module")
def nominal_windows():
    frame, _ = simulate(duration_s=420.0, seed=100, fault_rate_per_min=0.0)
    return make_windows(frame).nominal_features()


@pytest.fixture(scope="module")
def faulty_windows():
    frame, events = simulate(duration_s=420.0, seed=101)
    return make_windows(frame).clean(), events


@pytest.mark.parametrize("cls", DETECTORS)
def test_fit_score_shape(cls, nominal_windows):
    det = cls().fit(nominal_windows)
    scores = det.score(nominal_windows)
    assert scores.shape == (len(nominal_windows),)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize("cls", DETECTORS)
def test_predict_requires_calibration(cls, nominal_windows):
    det = cls().fit(nominal_windows)
    with pytest.raises(RuntimeError):
        det.predict(nominal_windows)


@pytest.mark.parametrize("cls", DETECTORS)
def test_calibration_respects_its_budget(cls, nominal_windows):
    """On the very data it was calibrated on, the alarm rate must match."""
    det = cls().fit(nominal_windows)
    det.calibrate(nominal_windows, false_alarm_rate=0.05)
    rate = det.predict(nominal_windows).mean()
    assert rate <= 0.06


@pytest.mark.parametrize("cls", DETECTORS)
def test_faults_score_higher_than_healthy(cls, nominal_windows, faulty_windows):
    """The central claim of the package, asserted for every detector."""
    windows, _ = faulty_windows
    det = cls().fit(nominal_windows)
    scores = det.score(windows.features)
    healthy = scores[windows.labels == 0]
    faulty = scores[windows.labels == 1]
    assert np.median(faulty) > np.median(healthy)


@pytest.mark.parametrize("cls", DETECTORS)
def test_rejects_empty_input(cls, nominal_windows):
    det = cls()
    with pytest.raises(ValueError):
        det.fit(nominal_windows.iloc[:0])


@pytest.mark.parametrize("cls", DETECTORS)
def test_rejects_bad_false_alarm_rate(cls, nominal_windows):
    det = cls().fit(nominal_windows)
    for bad in (0.0, 1.0, -0.1, 2.0):
        with pytest.raises(ValueError):
            det.calibrate(nominal_windows, false_alarm_rate=bad)


@pytest.mark.parametrize("cls", DETECTORS)
def test_scores_are_deterministic(cls, nominal_windows):
    a = cls().fit(nominal_windows).score(nominal_windows)
    b = cls().fit(nominal_windows).score(nominal_windows)
    np.testing.assert_allclose(a, b)


def test_physics_rules_needs_named_columns(nominal_windows):
    det = PhysicsRuleDetector()
    with pytest.raises(RuntimeError):
        det.fit(nominal_windows.to_numpy())


def test_physics_rules_rejects_missing_rule_columns(nominal_windows):
    det = PhysicsRuleDetector()
    trimmed = nominal_windows.drop(columns=["bus_voltage__min"])
    with pytest.raises(ValueError, match="missing rule columns"):
        det.fit(trimmed)


def test_physics_scores_stay_bounded(nominal_windows, faulty_windows):
    """Zero-variance residuals must not blow the score up to infinity."""
    windows, _ = faulty_windows
    det = PhysicsRuleDetector().fit(nominal_windows)
    scores = det.score(windows.features)
    assert np.isfinite(scores).all()
    assert scores.max() <= PhysicsRuleDetector.Z_CAP


def test_pca_keeps_fewer_components_than_features(nominal_windows):
    det = PCAResidualDetector().fit(nominal_windows)
    assert 0 < det.n_components_ < nominal_windows.shape[1]


@pytest.mark.parametrize("cls", [PCAResidualDetector, MLPAutoencoderDetector])
@pytest.mark.parametrize("aggregation", ["rmse", "studentized_max"])
def test_both_residual_aggregations_are_usable(cls, aggregation, nominal_windows, faulty_windows):
    """Either aggregation must run and rank faults above healthy driving.

    Which one *wins* depends on how much nominal data the model saw -- with
    a full training run the studentized form is clearly better (see
    docs/RESULTS.md), but that comparison belongs in the experiment, not in
    a unit test that would turn flaky on a different split.
    """
    windows, _ = faulty_windows
    det = cls(aggregation=aggregation).fit(nominal_windows)
    scores = det.score(windows.features)
    assert np.isfinite(scores).all()
    assert np.median(scores[windows.labels == 1]) > np.median(scores[windows.labels == 0])


def test_autoencoder_actually_trains(nominal_windows):
    det = MLPAutoencoderDetector(max_iter=60).fit(nominal_windows)
    assert det.n_iter_ > 1


def test_isolation_forest_accepts_numpy(nominal_windows):
    det = IsolationForestDetector().fit(nominal_windows.to_numpy())
    assert det.score(nominal_windows.to_numpy()).shape[0] == len(nominal_windows)
