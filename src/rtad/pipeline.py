"""The experiment: generate, split, fit, calibrate, score, compare.

The split is chronological and leak-aware. Detectors are fitted on nominal
windows from the *training* run only, the alarm threshold is picked on a
separate *calibration* run (also nominal), and every reported number comes
from a held-out *test* run containing faults the models have never seen.
Using three independent runs rather than slicing one keeps overlapping
windows from straddling a split boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .evaluate import EvalResult, evaluate
from .features import make_windows
from .models import DETECTORS, AnomalyDetector
from .simulator import simulate


@dataclass
class ExperimentConfig:
    """Knobs for a full comparison run."""

    train_minutes: float = 40.0
    calib_minutes: float = 20.0
    test_minutes: float = 120.0
    window_s: float = 2.0
    stride_s: float = 0.5
    false_alarm_rate: float = 0.01
    seed: int = 20260924


def _fmt_latency(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}s"


def run_experiment(
    config: ExperimentConfig | None = None,
    detectors: tuple[type[AnomalyDetector], ...] = DETECTORS,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[EvalResult], dict[str, object]]:
    """Fit every detector and score them on a common held-out run.

    Returns
    -------
    table, results, artefacts
        ``table`` is the comparison summary, ``results`` the full
        :class:`~rtad.evaluate.EvalResult` objects, and ``artefacts`` the
        intermediate data (useful for plotting and for tests).
    """
    cfg = config or ExperimentConfig()
    rng = np.random.default_rng(cfg.seed)
    seeds = [int(s) for s in rng.integers(0, 2**31 - 1, size=3)]

    # Training and calibration runs carry no injected faults at all.
    train_df, _ = simulate(
        duration_s=cfg.train_minutes * 60.0,
        seed=seeds[0],
        fault_rate_per_min=0.0,
    )
    calib_df, _ = simulate(
        duration_s=cfg.calib_minutes * 60.0,
        seed=seeds[1],
        fault_rate_per_min=0.0,
    )
    test_df, test_events = simulate(
        duration_s=cfg.test_minutes * 60.0,
        seed=seeds[2],
    )

    win_kwargs = {"window_s": cfg.window_s, "stride_s": cfg.stride_s}
    train_ws = make_windows(train_df, **win_kwargs)
    calib_ws = make_windows(calib_df, **win_kwargs)
    test_ws = make_windows(test_df, **win_kwargs)

    X_train = train_ws.nominal_features()
    X_calib = calib_ws.nominal_features()
    # Detection latency is measured against the *full* test stream, so keep
    # the unfiltered windows for event scoring and filter only for metrics.
    scored = test_ws.clean()

    if verbose:
        dropped = len(test_ws) - len(scored)
        print(
            f"train {X_train.shape[0]} nominal windows | "
            f"calibrate {X_calib.shape[0]} | "
            f"test {len(scored)} scorable windows "
            f"({int(scored.labels.sum())} anomalous, {dropped} ambiguous excluded), "
            f"{len(test_events)} events"
        )

    results: list[EvalResult] = []
    scores_by_detector: dict[str, np.ndarray] = {}

    for cls in detectors:
        det = cls()
        det.fit(X_train)
        det.calibrate(X_calib, false_alarm_rate=cfg.false_alarm_rate)

        # Event-level scoring needs predictions over every window, in order.
        preds_all = det.predict(test_ws.features)
        scores_scored = det.score(scored.features)
        preds_scored = det.predict(scored.features)
        scores_by_detector[det.name] = det.score(test_ws.features)

        res = evaluate(
            detector_name=det.name,
            y_true=scored.labels,
            scores=scores_scored,
            y_pred=preds_scored,
            events=test_events,
            window_ends=test_ws.ends,
            event_preds=preds_all,
            stride_s=cfg.stride_s,
        )
        results.append(res)
        if verbose:
            print(
                f"  {det.name:18s} PR-AUC={res.pr_auc:.3f}  F1={res.f1:.3f}  "
                f"event recall={res.event_recall:.2f}  "
                f"latency={_fmt_latency(res.median_latency_s)}"
            )

    table = pd.DataFrame([r.as_row() for r in results])
    artefacts = {
        "test_frame": test_df,
        "test_events": test_events,
        "windows": test_ws,
        "scored": scored,
        "scores": scores_by_detector,
        "config": cfg,
    }
    return table, results, artefacts


def per_mode_table(results: list[EvalResult]) -> pd.DataFrame:
    """Recall per fault mode, one row per detector."""
    rows = []
    for r in results:
        row: dict[str, object] = {"detector": r.detector}
        row.update({m: round(v, 3) for m, v in r.per_mode_recall.items()})
        rows.append(row)
    return pd.DataFrame(rows).fillna("-")
