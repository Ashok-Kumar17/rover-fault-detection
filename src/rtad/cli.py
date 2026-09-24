"""Command line entry point: ``python -m rtad``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .pipeline import ExperimentConfig, per_mode_table, run_experiment
from .signals import SAMPLE_RATE_HZ
from .simulator import simulate


def _cmd_simulate(args: argparse.Namespace) -> int:
    frame, events = simulate(duration_s=args.minutes * 60.0, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    print(f"wrote {len(frame)} samples and {len(events)} fault events to {out}")
    for ev in events[: args.show]:
        wheel = f"  wheel={ev.wheel}" if ev.wheel else ""
        print(
            f"  {ev.mode:16s} {ev.start / SAMPLE_RATE_HZ:7.1f}s"
            f" -> {ev.end / SAMPLE_RATE_HZ:7.1f}s{wheel}"
        )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig(
        train_minutes=args.train_minutes,
        calib_minutes=args.calib_minutes,
        test_minutes=args.test_minutes,
        false_alarm_rate=args.false_alarm_rate,
        seed=args.seed,
    )
    table, results, artefacts = run_experiment(cfg)

    print("\n== detector comparison ==")
    print(table.to_string(index=False))
    print("\n== event recall by fault mode ==")
    print(per_mode_table(results).to_string(index=False))

    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "comparison.csv", index=False)
        per_mode_table(results).to_csv(out / "per_mode_recall.csv", index=False)
        print(f"\nresults written to {out}/")

        if args.figures:
            from . import plots

            scored = artefacts["scored"]
            windows = artefacts["windows"]
            scores_all = artefacts["scores"]
            scored_scores = {
                name: s[windows.valid] for name, s in scores_all.items()
            }
            plots.plot_score_trace(
                windows, scores_all, artefacts["test_events"], SAMPLE_RATE_HZ,
                out / "score_trace.png",
            )
            plots.plot_pr_curves(scored.labels, scored_scores, results, out / "pr_curves.png")
            plots.plot_per_mode_recall(results, out / "per_mode_recall.png")
            print(f"figures written to {out}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rtad",
        description="Anomaly detection for four-wheel rover telemetry.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="generate a labelled telemetry log")
    sim.add_argument("--minutes", type=float, default=10.0)
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--out", default="data/telemetry.csv")
    sim.add_argument("--show", type=int, default=10, help="fault events to print")
    sim.set_defaults(func=_cmd_simulate)

    ev = sub.add_parser("evaluate", help="fit every detector and compare them")
    ev.add_argument("--train-minutes", type=float, default=40.0)
    ev.add_argument("--calib-minutes", type=float, default=20.0)
    ev.add_argument("--test-minutes", type=float, default=120.0)
    ev.add_argument("--false-alarm-rate", type=float, default=0.01)
    ev.add_argument("--seed", type=int, default=20260924)
    ev.add_argument("--out", default="results", help="directory for CSVs and figures")
    ev.add_argument("--figures", action="store_true", help="also render PNG figures")
    ev.set_defaults(func=_cmd_evaluate)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pd.set_option("display.width", 200)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
