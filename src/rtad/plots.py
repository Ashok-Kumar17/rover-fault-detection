"""Figures for the report: score traces, PR curves and per-mode recall."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written, never shown
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from .evaluate import EvalResult  # noqa: E402
from .features import WindowSet  # noqa: E402
from .simulator import FaultEvent  # noqa: E402

_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e")


def _style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)


def plot_score_trace(
    windows: WindowSet,
    scores: dict[str, np.ndarray],
    events: list[FaultEvent],
    sample_rate_hz: float,
    path: str | Path,
    max_seconds: float = 300.0,
) -> Path:
    """Anomaly score over time with the injected faults shaded behind it."""
    t = windows.ends / sample_rate_hz
    keep = t <= max_seconds

    fig, axes = plt.subplots(len(scores), 1, figsize=(11, 2.1 * len(scores)), sharex=True)
    axes = np.atleast_1d(axes)

    for ax, (name, s), colour in zip(axes, scores.items(), _PALETTE, strict=False):
        for ev in events:
            start, end = ev.start / sample_rate_hz, ev.end / sample_rate_hz
            if start <= max_seconds:
                ax.axvspan(start, end, color="0.82", zorder=0)
        ax.plot(t[keep], s[keep], color=colour, linewidth=0.9)
        ax.set_yscale("log")
        ax.set_ylabel(name.replace("_", "\n"), fontsize=8)
        _style(ax)

    axes[-1].set_xlabel("time (s)")
    axes[0].set_title("Anomaly score over time (grey bands = injected faults)", fontsize=11)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pr_curves(
    y_true: np.ndarray,
    scores: dict[str, np.ndarray],
    results: list[EvalResult],
    path: str | Path,
) -> Path:
    """Precision-recall curves, with the no-skill baseline marked."""
    ap = {r.detector: r.pr_auc for r in results}
    fig, ax = plt.subplots(figsize=(6.2, 4.6))

    for (name, s), colour in zip(scores.items(), _PALETTE, strict=False):
        precision, recall, _ = precision_recall_curve(y_true, s)
        ax.plot(recall, precision, label=f"{name} (AP={ap.get(name, float('nan')):.3f})",
                color=colour, linewidth=1.6)

    base = float(np.mean(y_true))
    ax.axhline(base, color="0.5", linestyle="--", linewidth=1.0, label=f"no skill ({base:.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-recall on held-out telemetry", fontsize=11)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_per_mode_recall(results: list[EvalResult], path: str | Path) -> Path:
    """Grouped bars of event recall per fault mode."""
    modes = sorted({m for r in results for m in r.per_mode_recall})
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    width = 0.8 / max(len(results), 1)
    x = np.arange(len(modes))

    for i, (r, colour) in enumerate(zip(results, _PALETTE, strict=False)):
        vals = [r.per_mode_recall.get(m, 0.0) for m in modes]
        ax.bar(x + i * width, vals, width=width, label=r.detector, color=colour)

    ax.set_xticks(x + width * (len(results) - 1) / 2)
    ax.set_xticklabels([m.replace("_", "\n") for m in modes], fontsize=8)
    ax.set_ylabel("event recall")
    ax.set_ylim(0, 1.05)
    ax.set_title("Which faults each detector actually catches", fontsize=11)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    _style(ax)
    fig.tight_layout()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
