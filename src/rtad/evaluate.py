"""Scoring that reflects how a detector would actually be used.

Window-level precision and recall are the standard numbers, but on a rover
they are not the whole story. Two detectors with identical F1 are not
equally useful if one raises the alarm half a second into a motor stall
and the other takes eight seconds. So this module reports three views:

* **Window level** -- ranking quality (PR-AUC, ROC-AUC) and operating-point
  quality (precision, recall, F1) at a calibrated threshold.
* **Event level** -- what fraction of injected faults were caught at all,
  and how long each took to catch.
* **Per-mode** -- recall broken down by fault type, because an aggregate
  recall of 0.9 hides a detector that never sees gyro drift.

False alarms are reported per hour rather than as a rate, since that is the
unit an operator budgets in.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .signals import SAMPLE_RATE_HZ
from .simulator import FaultEvent


@dataclass
class EvalResult:
    """Everything worth knowing about one detector on one dataset."""

    detector: str
    pr_auc: float
    roc_auc: float
    precision: float
    recall: float
    f1: float
    false_alarms_per_hour: float
    event_recall: float
    median_latency_s: float | None
    per_mode_recall: dict[str, float] = field(default_factory=dict)
    n_events: int = 0
    n_windows: int = 0

    def as_row(self) -> dict[str, object]:
        """Flat dict for building a comparison table."""
        return {
            "detector": self.detector,
            "PR-AUC": round(self.pr_auc, 3),
            "ROC-AUC": round(self.roc_auc, 3),
            "precision": round(self.precision, 3),
            "recall": round(self.recall, 3),
            "F1": round(self.f1, 3),
            "FA/hour": round(self.false_alarms_per_hour, 2),
            "event recall": round(self.event_recall, 3),
            "median latency (s)": (
                None if self.median_latency_s is None else round(self.median_latency_s, 2)
            ),
        }


def _prf(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def event_detection(
    events: list[FaultEvent],
    window_ends: np.ndarray,
    y_pred: np.ndarray,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> tuple[float, list[float], dict[str, float]]:
    """Measure how many faults were caught, and how quickly.

    A fault counts as detected if any window closing inside its active span
    raises an alarm. Latency is measured from fault onset to the end of the
    first such window -- the earliest moment the detector could physically
    have known, given it needs a full window of evidence.
    """
    latencies: list[float] = []
    detected_flags: list[bool] = []
    by_mode: dict[str, list[bool]] = {}

    for ev in events:
        inside = (window_ends >= ev.start) & (window_ends < ev.end)
        alarms = np.flatnonzero(inside & (y_pred == 1))
        found = alarms.size > 0
        detected_flags.append(found)
        by_mode.setdefault(ev.mode, []).append(found)
        if found:
            first_end = int(window_ends[alarms[0]])
            latencies.append((first_end - ev.start) / sample_rate_hz)

    event_recall = float(np.mean(detected_flags)) if detected_flags else 0.0
    per_mode = {m: float(np.mean(v)) for m, v in sorted(by_mode.items())}
    return event_recall, latencies, per_mode


def evaluate(
    detector_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    y_pred: np.ndarray,
    events: list[FaultEvent],
    window_ends: np.ndarray,
    event_preds: np.ndarray,
    stride_s: float,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
) -> EvalResult:
    """Assemble the full result for one detector.

    ``y_true``/``scores``/``y_pred`` cover the scorable windows only, while
    ``window_ends``/``event_preds`` cover every window in the run -- event
    recall and latency have to see the unfiltered stream to know when an
    alarm first fired.
    """
    if not (len(y_true) == len(scores) == len(y_pred)):
        raise ValueError("y_true, scores and y_pred must be the same length")
    if len(window_ends) != len(event_preds):
        raise ValueError("window_ends and event_preds must be the same length")

    # Ranking metrics are undefined if one class is absent.
    if len(np.unique(y_true)) < 2:
        pr_auc = roc_auc = float("nan")
    else:
        pr_auc = float(average_precision_score(y_true, scores))
        roc_auc = float(roc_auc_score(y_true, scores))

    precision, recall, f1 = _prf(y_true, y_pred)

    false_alarms = int(((y_pred == 1) & (y_true == 0)).sum())
    nominal_windows = int((y_true == 0).sum())
    nominal_hours = nominal_windows * stride_s / 3600.0
    fa_per_hour = false_alarms / nominal_hours if nominal_hours > 0 else float("nan")

    event_recall, latencies, per_mode = event_detection(
        events, window_ends, event_preds, sample_rate_hz
    )

    return EvalResult(
        detector=detector_name,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        precision=precision,
        recall=recall,
        f1=f1,
        false_alarms_per_hour=fa_per_hour,
        event_recall=event_recall,
        median_latency_s=float(np.median(latencies)) if latencies else None,
        per_mode_recall=per_mode,
        n_events=len(events),
        n_windows=len(y_true),
    )
