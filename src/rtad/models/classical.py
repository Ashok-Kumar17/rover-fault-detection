"""Rule-based, tree-based and linear detectors.

Three rungs of a ladder. The physics baseline is what an engineer would
write by hand in an afternoon; everything more sophisticated has to beat
it to justify itself. Reporting that comparison honestly is the point --
a learned model that cannot outperform four thresholds is not worth
deploying on a rover.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .base import AnomalyDetector


class PhysicsRuleDetector(AnomalyDetector):
    """Hand-written thresholds on the physics residuals.

    Scores each window by how many robust standard deviations its worst
    residual sits from the nominal median, then takes the maximum. No
    learning beyond per-feature centring and scaling.
    """

    name = "physics_rules"

    #: Residual features an engineer would watch, by feature-name prefix.
    RULE_FEATURES = (
        "rpm_spread__max",
        "current_spread__max",
        "speed_residual__max",
        "speed_residual__min",
        # Both tails matter: a gyro drifting high pushes the wheel-vs-gyro
        # residual negative, which a max-only rule would never see.
        "yaw_residual__max",
        "yaw_residual__min",
        # Slow sensor bias hides from min/max -- during turns the residual
        # swings wider than the drift itself. Averaged over a window the
        # turn transients cancel and the bias is all that survives.
        "yaw_residual__mean",
        "speed_residual__mean",
        "frame_lateness__max",
        "bus_voltage__min",
        # Rate, not level. Absolute temperature spread stays elevated for a
        # minute after a stall clears, so it keeps firing on a rover that has
        # already recovered. How fast the spread is *growing* separates an
        # active fault from a motor that is simply still warm.
        "temp_spread__slope",
    )

    #: Absolute floor on a feature's scale. Some residuals are *identically*
    #: zero across nominal data -- frame lateness on a bus that never drops a
    #: frame -- so their MAD is zero and any later deviation would divide by
    #: nothing. The floor must key off spread, never off the feature's
    #: absolute level: bus voltage sits near 47 V but varies by ~0.1 V, and a
    #: level-proportional floor would hide a 5 V brownout entirely.
    SCALE_FLOOR_ABS = 1e-6

    #: Cap on any single z-score. Features whose nominal MAD collapses to
    #: zero (frame lateness on a bus that never drops a frame) would
    #: otherwise divide by the floor and return effectively infinite scores.
    #: The cap sits far above the nominal range -- healthy windows reach the
    #: high tens on skewed features like wheel-speed spread -- so it bounds
    #: pathological values without ever clipping normal driving.
    Z_CAP = 1.0e4

    #: Quantile of the nominal z distribution used to normalise each feature.
    TAIL_QUANTILE = 0.999

    def __init__(self) -> None:
        super().__init__()
        self._idx: np.ndarray | None = None
        self._centre: np.ndarray | None = None
        self._scale: np.ndarray | None = None
        self._tail: np.ndarray | None = None

    def _resolve_indices(self) -> np.ndarray:
        if self.feature_names_ is None:
            raise RuntimeError("PhysicsRuleDetector needs a DataFrame so it can find its columns")
        missing = [f for f in self.RULE_FEATURES if f not in self.feature_names_]
        if missing:
            raise ValueError(f"feature matrix is missing rule columns: {missing}")
        return np.array([self.feature_names_.index(f) for f in self.RULE_FEATURES])

    def _fit(self, X: np.ndarray) -> None:
        self._idx = self._resolve_indices()
        block = X[:, self._idx]
        self._centre = np.median(block, axis=0)
        # Median absolute deviation, rescaled to be comparable to a std dev.
        mad = np.median(np.abs(block - self._centre), axis=0) * 1.4826
        # Fall back to the standard deviation where the MAD collapses, and
        # only then to the absolute floor.
        scale = np.where(mad > 0, mad, block.std(axis=0))
        self._scale = np.maximum(scale, self.SCALE_FLOOR_ABS)

        # Each residual has its own nominal tail: wheel-speed spread is
        # heavy-tailed and routinely reaches z ~ 80 on healthy driving, while
        # bus voltage barely moves. Taking a raw max would let the noisiest
        # feature set the bar for every other one, hiding a 40-sigma voltage
        # sag behind ordinary wheel chatter. Dividing by each feature's own
        # nominal tail puts them on equal footing, so a score above 1 means
        # "unusual for *this* channel".
        z = np.abs((block - self._centre) / self._scale)
        tail = np.quantile(z, self.TAIL_QUANTILE, axis=0)
        self._tail = np.maximum(tail, 1.0)

    def _score(self, X: np.ndarray) -> np.ndarray:
        assert self._idx is not None and self._centre is not None
        assert self._scale is not None and self._tail is not None
        # Two-sided: a rail that sags matters as much as a current that spikes.
        z = np.abs((X[:, self._idx] - self._centre) / self._scale)
        return np.clip(z / self._tail, 0.0, self.Z_CAP).max(axis=1)


class IsolationForestDetector(AnomalyDetector):
    """Isolation Forest over the full window-feature space."""

    name = "isolation_forest"

    def __init__(
        self,
        n_estimators: int = 300,
        max_samples: int | str = "auto",
        random_state: int = 0,
    ) -> None:
        super().__init__()
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination="auto",
            random_state=random_state,
            n_jobs=-1,
        )

    def _fit(self, X: np.ndarray) -> None:
        self.model.fit(self.scaler.fit_transform(X))

    def _score(self, X: np.ndarray) -> np.ndarray:
        # score_samples is higher for inliers; negate so higher means worse.
        return -self.model.score_samples(self.scaler.transform(X))


class PCAResidualDetector(AnomalyDetector):
    """Reconstruction error from a low-rank model of nominal behaviour.

    Healthy telemetry is highly correlated -- four wheels doing roughly the
    same thing -- so it lives near a low-dimensional subspace. A fault
    breaks those correlations and pushes the window off that subspace,
    which shows up as reconstruction error.
    """

    name = "pca_residual"

    def __init__(
        self,
        variance_kept: float = 0.95,
        random_state: int = 0,
        aggregation: str = "studentized_max",
    ) -> None:
        super().__init__()
        self.scaler = RobustScaler()
        self.variance_kept = variance_kept
        self.aggregation = aggregation
        self.pca = PCA(n_components=variance_kept, svd_solver="full", random_state=random_state)
        self._residual_scale: np.ndarray | None = None

    def _residuals(self, X: np.ndarray) -> np.ndarray:
        Z = self.scaler.transform(X)
        return Z - self.pca.inverse_transform(self.pca.transform(Z))

    def _fit(self, X: np.ndarray) -> None:
        self.pca.fit(self.scaler.fit_transform(X))
        # How large is each feature's residual on healthy data? Dividing by
        # this turns "reconstruction error" into "how surprising is this
        # feature", so a fault touching three of 160 features is not
        # averaged into insignificance by the other 157.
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
    def n_components_(self) -> int:
        return int(self.pca.n_components_)
