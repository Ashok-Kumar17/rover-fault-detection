"""Rover telemetry anomaly detection.

Detect drivetrain, power, sensor and bus faults in four-wheel rover
telemetry using models fitted on healthy driving alone.
"""

from .features import WindowSet, derived_signals, make_windows
from .pipeline import ExperimentConfig, per_mode_table, run_experiment
from .simulator import FaultEvent, RoverSimulator, SimConfig, simulate

__version__ = "0.1.0"

__all__ = [
    "simulate",
    "RoverSimulator",
    "SimConfig",
    "FaultEvent",
    "make_windows",
    "derived_signals",
    "WindowSet",
    "run_experiment",
    "ExperimentConfig",
    "per_mode_table",
    "__version__",
]
