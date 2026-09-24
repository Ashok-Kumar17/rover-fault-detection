"""Anomaly detectors, from hand-written rules to a neural autoencoder."""

from .autoencoder import MLPAutoencoderDetector
from .base import AnomalyDetector
from .classical import IsolationForestDetector, PCAResidualDetector, PhysicsRuleDetector

#: Every detector, in increasing order of capacity.
DETECTORS = (
    PhysicsRuleDetector,
    PCAResidualDetector,
    IsolationForestDetector,
    MLPAutoencoderDetector,
)

__all__ = [
    "AnomalyDetector",
    "PhysicsRuleDetector",
    "PCAResidualDetector",
    "IsolationForestDetector",
    "MLPAutoencoderDetector",
    "DETECTORS",
]
