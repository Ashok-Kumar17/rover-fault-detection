"""Common interface shared by every detector in this package.

All detectors here are *semi-supervised* in the practical sense: they are
fitted on nominal telemetry only and score how poorly new data matches
that baseline. Fault labels are used to evaluate, never to fit. That is
the honest setting for a rover -- you have plenty of healthy driving and
almost no labelled failures.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class AnomalyDetector(ABC):
    """Fit on nominal data, emit an anomaly score where higher is worse."""

    #: Human-readable name used in result tables.
    name: str = "detector"

    def __init__(self) -> None:
        self.threshold_: float | None = None
        self.feature_names_: list[str] | None = None

    # -- to implement in subclasses -----------------------------------
    @abstractmethod
    def _fit(self, X: np.ndarray) -> None: ...

    @abstractmethod
    def _score(self, X: np.ndarray) -> np.ndarray: ...

    # -- shared plumbing ----------------------------------------------
    @staticmethod
    def _as_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr = (
            X.to_numpy(dtype=float)
            if isinstance(X, pd.DataFrame)
            else np.asarray(X, dtype=float)
        )
        if arr.ndim != 2:
            raise ValueError(f"expected a 2-D feature matrix, got shape {arr.shape}")
        return arr

    def fit(self, X: pd.DataFrame | np.ndarray) -> AnomalyDetector:
        """Fit on nominal windows only."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = list(X.columns)
        arr = self._as_array(X)
        if len(arr) == 0:
            raise ValueError("cannot fit on an empty feature matrix")
        self._fit(arr)
        return self

    def score(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Anomaly score per row; higher means more anomalous."""
        return self._score(self._as_array(X))

    def calibrate(
        self,
        X_nominal: pd.DataFrame | np.ndarray,
        false_alarm_rate: float = 0.01,
    ) -> float:
        """Pick a threshold from held-out nominal data.

        The threshold is the ``1 - false_alarm_rate`` quantile of nominal
        scores, so the budget is expressed the way an operator thinks about
        it: "how often am I willing to be interrupted for nothing?"
        """
        if not 0.0 < false_alarm_rate < 1.0:
            raise ValueError("false_alarm_rate must lie in (0, 1)")
        scores = self.score(X_nominal)
        self.threshold_ = float(np.quantile(scores, 1.0 - false_alarm_rate))
        return self.threshold_

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Binary alarm flags using the calibrated threshold."""
        if self.threshold_ is None:
            raise RuntimeError("call calibrate() before predict()")
        return (self.score(X) > self.threshold_).astype(int)
