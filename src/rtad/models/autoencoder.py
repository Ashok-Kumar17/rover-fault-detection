"""A neural autoencoder detector trained on nominal telemetry only.

The network is a bottlenecked multilayer perceptron trained to reconstruct
its own input. Fed only healthy windows, it learns the correlation
structure of a working rover; anything that violates that structure
reconstructs badly and scores high.

This is the nonlinear counterpart to :class:`~rtad.models.classical.PCAResidualDetector`.
Comparing the two answers a question worth asking out loud: does the extra
capacity actually buy anything on this problem, or is the nominal manifold
close enough to linear that PCA already captures it?
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler

from .base import AnomalyDetector


class MLPAutoencoderDetector(AnomalyDetector):
    """Bottlenecked MLP autoencoder scored by per-window reconstruction error.

    Parameters
    ----------
    bottleneck:
        Width of the narrowest layer. Smaller forces a more compressed
        summary of nominal behaviour.
    hidden:
        Width of the encoder and decoder layers either side of the bottleneck.
    max_iter:
        Adam epochs. Early stopping guards against overfitting the nominal set.
    """

    name = "mlp_autoencoder"

    def __init__(
        self,
        bottleneck: int = 12,
        hidden: int = 64,
        max_iter: int = 400,
        random_state: int = 0,
        aggregation: str = "studentized_max",
    ) -> None:
        super().__init__()
        self.scaler = RobustScaler()
        self.aggregation = aggregation
        self._residual_scale: np.ndarray | None = None
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden, bottleneck, hidden),
            activation="tanh",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=max_iter,
            early_stopping=True,
            n_iter_no_change=20,
            validation_fraction=0.15,
            random_state=random_state,
        )

    def _residuals(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X)
        return Z - self.model.predict(Z)

    def _fit(self, X: np.ndarray) -> None:
        Z = self.scaler.fit_transform(X)
        with warnings.catch_warnings():
            # Early stopping legitimately halts before max_iter.
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.model.fit(Z, Z)
        # Per-feature residual scale on healthy data, so a fault confined to
        # a few channels is not diluted by the rest (see PCAResidualDetector).
        res = self._residuals(X)
        mad = np.median(np.abs(res - np.median(res, axis=0)), axis=0) * 1.4826
        self._residual_scale = np.maximum(mad, 1e-3)

    def _score(self, X: np.ndarray) -> np.ndarray:
        res = self._residuals(X)
        if self.aggregation == "rmse":
            return np.sqrt((res**2).mean(axis=1))
        assert self._residual_scale is not None
        return np.abs(res / self._residual_scale).max(axis=1)

    @property
    def n_iter_(self) -> int:
        return int(self.model.n_iter_)
