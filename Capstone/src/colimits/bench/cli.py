"""Command-line entry point.

Three subcommands cover the whole workflow:

``list``      show the available solvers and instance families
``run``       execute an experiment and write a results bundle
``analyse``   read a results bundle and print the limit analysis

Every experiment is fully described by its command line, and the command line
is written into the metadata file alongside the results, so any table in the
report can be traced back to the exact invocation that produced it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from ..analysis.limits import (
    ablation_table,
    convergence_summary,
    domination_matrix,
    headline_findings,
    performance_profile,
    scaling_limits,
    summarise,
)
from .registry import list_families, list_solvers
from .runner import ExperimentConfig, run_experiment, save_results

__all__ = ["main"]

DEFAULT_SUITE = [
    "tsp:structure=uniform",
    "cvrp:structure=uniform",
    "vrptw:structure=uniform",
    "pfsp:machines=10",
    "jssp:machines=8",
    "knapsack:correlation=strong",
    "binpacking:family=triplet",
    "qap:structure=random",
    "setcover:density=0.05",
    "maxcut:degree=6",
]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="colimits", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="show available solvers and instance families")

    run = sub.add_parser("run", help="run an experiment")
    run.add_argument("--solvers", nargs="+", default=["ils", "sa", "alns", "uphh"])
    run.add_argument("--instances", nargs="+", default=DEFAULT_SUITE)
    run.add_argument("--sizes", nargs="+", type=int, default=None, help="override n; omit to take sizes from the specs")
    run.add_argument("--repetitions", type=int, default=3)
    run.add_argument("--seconds", type=float, default=5.0)
    run.add_argument("--max-evaluations", type=int, default=10_000_000)
    run.add_argument("--seed", type=int, default=20260730)
    run.add_argument("--out", default="results")
    run.add_argument("--tag", default="run")
    run.add_argument("--random-start", action="store_true", help="start from random rather than greedy solutions")
    run.add_argument("--quiet", action="store_true")

    analyse = sub.add_parser("analyse", help="analyse a results bundle")
    analyse.add_argument("results", help="path to a *_results.csv file")
    analyse.add_argument("--traces", default=None, help="path to the matching *_traces.csv")
    analyse.add_argument("--threshold", type=float, default=2.0, help="gap threshold in percent")
    analyse.add_argument("--out", default=None, help="directory to write analysis tables into")
    return parser


def _print_table(title: str, frame: pd.DataFrame, max_rows: int = 40) -> None:
    print(f"\n{title}\n{'=' * len(title)}")
    if frame is None or frame.empty:
        print("(no data)")
        return
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(frame.head(max_rows).to_string(index=False))
    if len(frame) > max_rows:
        print(f"... {len(frame) - max_rows} more rows")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "list":
        print("solvers:")
        for name in list_solvers():
            print(f"  {name}")
        print("\ninstance families:")
        for name in list_families():
            print(f"  {name}")
        return 0

    if args.command == "run":
        config = ExperimentConfig(
            solvers=args.solvers,
            instances=args.instances,
            sizes=args.sizes,
            repetitions=args.repetitions,
            seconds=args.seconds,
            max_evaluations=args.max_evaluations,
            base_seed=args.seed,
            greedy_start=not args.random_start,
            verbose=not args.quiet,
        )
        frame = run_experiment(config)
        if frame.empty:
            print("no successful runs", file=sys.stderr)
            return 1
        frame.attrs["config"]["command"] = " ".join(sys.argv)
        paths = save_results(frame, args.out, args.tag)
        for key, path in paths.items():
            print(f"wrote {key}: {path}")
        _print_table("Summary by domain and solver", summarise(frame))
        for line in headline_findings(frame):
            print(f"\n* {line}")
        return 0

    if args.command == "analyse":
        results_path = Path(args.results)
        frame = pd.read_csv(results_path)
        traces_path = Path(args.traces) if args.traces else Path(str(results_path).replace("_results", "_traces"))
        traces = pd.read_csv(traces_path) if traces_path.exists() else pd.DataFrame()

        tables = {
            "summary": summarise(frame),
            "scaling_limits": scaling_limits(frame, args.threshold),
            "domination": domination_matrix(frame),
            "convergence": convergence_summary(traces),
            "ablation": ablation_table(frame),
            "performance_profile": performance_profile(frame),
        }
        for name, table in tables.items():
            if name != "performance_profile":
                _print_table(name.replace("_", " ").title(), table)

        print("\nHeadline findings\n=================")
        for line in headline_findings(frame, args.threshold):
            print(f"* {line}")

        if args.out:
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            for name, table in tables.items():
                table.to_csv(out / f"{name}.csv", index=False)
            print(f"\nwrote analysis tables to {out}")
        return 0

    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
