"""The experiment runner.

Runs the full cross product of solvers, instances and seeds under identical
budgets and writes one tidy row per run. Two details matter more than they look.

**A fresh domain per run.** Domains cache neighbour lists and distance matrices;
reusing one across runs would let a later solver inherit work a previous one
paid for. Every run rebuilds its instance from the seeded generator, so the
instance is bit-identical and the accounting is clean.

**A shared best-found column.** Most of the ten domains have no published
optimum for generated instances, so gaps are computed against the best value any
solver found on that instance across the whole experiment, and the column is
named to make that unambiguous. Where a proven optimum or a valid bound does
exist, it is used instead and flagged.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from ..algorithms.base import SolverResult
from ..algorithms.exact import lower_bound, proven_optimum
from ..core.budget import Budget
from ..core.rng import spawn_seeds
from .registry import make_instance, make_solver

__all__ = ["ExperimentConfig", "run_experiment", "run_single", "save_results"]


class ExperimentConfig:
    """Declarative description of one experiment."""

    def __init__(
        self,
        solvers: Sequence[str],
        instances: Sequence[str],
        sizes: Sequence[int] | None = None,
        repetitions: int = 5,
        seconds: float = 10.0,
        max_evaluations: int = 10_000_000,
        base_seed: int = 20260730,
        greedy_start: bool = True,
        verbose: bool = True,
    ) -> None:
        self.solvers = list(solvers)
        self.instances = list(instances)
        self.sizes = list(sizes) if sizes else [None]
        self.repetitions = int(repetitions)
        self.seconds = float(seconds)
        self.max_evaluations = int(max_evaluations)
        self.base_seed = int(base_seed)
        self.greedy_start = bool(greedy_start)
        self.verbose = bool(verbose)

    def cells(self) -> list[tuple[str, str, int | None, int]]:
        seeds = spawn_seeds(self.base_seed, self.repetitions)
        out = []
        for spec in self.instances:
            for size in self.sizes:
                for rep, seed in enumerate(seeds):
                    for solver in self.solvers:
                        out.append((solver, spec, size, seed))
        return out

    def as_dict(self) -> dict[str, Any]:
        return {
            "solvers": self.solvers,
            "instances": self.instances,
            "sizes": self.sizes,
            "repetitions": self.repetitions,
            "seconds": self.seconds,
            "max_evaluations": self.max_evaluations,
            "base_seed": self.base_seed,
            "greedy_start": self.greedy_start,
        }


def run_single(
    solver_name: str,
    instance_spec: str,
    size: int | None,
    seed: int,
    seconds: float,
    max_evaluations: int = 10_000_000,
    greedy_start: bool = True,
    solver_params: dict[str, Any] | None = None,
) -> SolverResult:
    """One (solver, instance, seed) cell, in a freshly built domain."""
    domain = make_instance(instance_spec, n=size, seed=seed % (2**31))
    solver = make_solver(solver_name, **(solver_params or {}))
    budget = Budget(wall_seconds=seconds, evaluations=max_evaluations)
    result = solver.solve(domain, budget, seed=seed % (2**31), greedy_start=greedy_start)
    result.extra["instance_spec"] = instance_spec
    result.extra["size"] = domain.size
    bound, bound_kind = lower_bound(domain)
    if bound is not None:
        result.extra["bound"] = float(bound)
        result.extra["bound_kind"] = bound_kind
    optimum, optimum_source = proven_optimum(domain)
    if optimum is not None:
        result.extra["optimum"] = float(optimum)
        result.extra["optimum_source"] = optimum_source
    return result


def run_experiment(config: ExperimentConfig) -> pd.DataFrame:
    """Execute every cell of the configuration and return a tidy frame."""
    rows: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    cells = config.cells()
    started = time.time()

    for index, (solver_name, spec, size, seed) in enumerate(cells, start=1):
        if config.verbose:
            label = f"{spec}" + (f"/n={size}" if size else "")
            elapsed = time.time() - started
            print(
                f"[{index:>4}/{len(cells)}] {solver_name:<18} {label:<34} seed={seed % 10**6:<8} "
                f"elapsed={elapsed:6.1f}s",
                flush=True,
            )
        try:
            result = run_single(
                solver_name,
                spec,
                size,
                seed,
                config.seconds,
                config.max_evaluations,
                config.greedy_start,
            )
        except Exception as exc:  # pragma: no cover - keeps a long sweep alive
            print(f"    FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            continue

        row = result.as_row()
        row["instance_spec"] = spec
        rows.append(row)
        for point in result.trace:
            traces.append(
                {
                    "solver": result.solver,
                    "instance": result.instance,
                    "seed": result.seed,
                    "seconds": point.seconds,
                    "evaluations": point.evaluations,
                    "best": point.best,
                }
            )

    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = _attach_reference(frame)
    frame.attrs["traces"] = pd.DataFrame(traces)
    frame.attrs["config"] = config.as_dict()
    frame.attrs["environment"] = _environment()
    return frame


def _attach_reference(frame: pd.DataFrame) -> pd.DataFrame:
    """Add per-instance reference values and the gap each run achieved.

    The reference is the best objective anyone achieved on that instance unless
    a valid bound is tighter, in which case the bound wins and the column says
    so. Reporting which reference was used per row is what stops a reader from
    over-reading a small gap that was measured against a weak reference.
    """
    sense_max = frame["domain"].isin({"knapsack", "maxcut"})
    frame = frame.copy()
    frame["is_max"] = sense_max

    best_found = frame.groupby("instance")["objective"].transform(lambda s: s.max() if s.name else s.min())
    # groupby.transform loses the per-group sense, so recompute explicitly.
    refs = []
    for inst, group in frame.groupby("instance", sort=False):
        is_max = bool(group["is_max"].iloc[0])
        refs.append((inst, group["objective"].max() if is_max else group["objective"].min()))
    ref_map = dict(refs)
    frame["reference"] = frame["instance"].map(ref_map)
    frame["reference_kind"] = "best_found"

    if "x_bound" in frame.columns:
        bound = pd.to_numeric(frame["x_bound"], errors="coerce")
        tighter = bound.notna() & (
            np.where(frame["is_max"], bound < frame["reference"], bound > frame["reference"])
        )
        frame.loc[tighter, "reference"] = bound[tighter]
        frame.loc[tighter, "reference_kind"] = "valid_bound"

    # A proven optimum outranks everything: it is exact, so no run can beat it
    # and no weaker reference should displace it.
    if "x_optimum" in frame.columns:
        optimum = pd.to_numeric(frame["x_optimum"], errors="coerce")
        known = optimum.notna()
        frame.loc[known, "reference"] = optimum[known]
        frame.loc[known, "reference_kind"] = "proven_optimum"

    denom = frame["reference"].abs().replace(0, np.nan)
    raw_gap = np.where(
        frame["is_max"],
        (frame["reference"] - frame["objective"]) / denom,
        (frame["objective"] - frame["reference"]) / denom,
    )
    frame["gap_to_reference_pct"] = 100.0 * raw_gap
    frame.drop(columns=["is_max"], inplace=True)
    return frame


def _environment() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def save_results(frame: pd.DataFrame, directory: str | Path, tag: str = "run") -> dict[str, Path]:
    """Write results, traces and metadata as a self-describing bundle."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}

    results_path = directory / f"{tag}_results.csv"
    frame.to_csv(results_path, index=False)
    paths["results"] = results_path

    traces = frame.attrs.get("traces")
    if traces is not None and not traces.empty:
        trace_path = directory / f"{tag}_traces.csv"
        traces.to_csv(trace_path, index=False)
        paths["traces"] = trace_path

    meta_path = directory / f"{tag}_meta.json"
    meta_path.write_text(
        json.dumps(
            {"config": frame.attrs.get("config", {}), "environment": frame.attrs.get("environment", {})},
            indent=2,
        )
    )
    paths["meta"] = meta_path
    return paths
