"""Shared plumbing for the demos.

Each demo is a standalone script that can be run on its own, but they all need
the same four things: load a sample instance, run a panel of solvers fairly,
compare the answers against the best available reference, and check that the
answers are actually valid. Doing that once here keeps each demo file short
enough to read in one sitting, so the domain-specific part stays visible instead
of being buried in reporting code.

The fairness rules are the same ones the main experiment runner uses, and they
matter more than they look:

* **A fresh instance per run.** Domains cache distance matrices and neighbour
  lists. Reusing one across solvers would let a later solver inherit work an
  earlier one paid for.
* **The same dual budget for everyone.** Wall seconds and objective
  evaluations, whichever binds first.
* **The same seed set for everyone**, so differences between solvers are not
  differences between random draws.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

# Make the demos runnable directly (python demos/demo_01_tsp.py) as well as
# via the runner, without requiring the package to be installed in editable mode.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from colimits.algorithms.exact import lower_bound, proven_optimum  # noqa: E402
from colimits.bench.registry import make_solver  # noqa: E402
from colimits.core.budget import Budget  # noqa: E402
from colimits.core.domain import ProblemDomain  # noqa: E402
from colimits.core.rng import Rng  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
OUTPUTS = Path(__file__).resolve().parent / "outputs"

DEFAULT_SOLVERS = ("hillclimb", "sa", "ils", "alns", "uphh")
DEFAULT_SEEDS = (1, 2, 3)
DEFAULT_SECONDS = 1.5

WIDTH = 78


# ----------------------------------------------------------------------
# presentation
# ----------------------------------------------------------------------


def banner(number: str, title: str, subtitle: str = "") -> None:
    print()
    print("=" * WIDTH)
    print(f"  USE CASE {number}   {title}")
    if subtitle:
        print(f"  {subtitle}")
    print("=" * WIDTH)


def section(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def facts(pairs: Sequence[tuple[str, object]]) -> None:
    width = max(len(k) for k, _ in pairs)
    for k, v in pairs:
        print(f"  {k:<{width}}  {v}")


def table(frame: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:,.3f}".format):
        print(frame.to_string(index=False))


# ----------------------------------------------------------------------
# references
# ----------------------------------------------------------------------


def reference(domain: ProblemDomain, best_found: float | None = None) -> tuple[float | None, str]:
    """Best available yardstick, using the same three tiers as the main pipeline.

    A proven optimum makes a reported gap exact and outranks everything. Failing
    that, the tier is whichever of the analytic bound and the best value anyone
    actually achieved is *tighter*, because a loose bound produces gap figures
    that are arithmetically correct and completely uninformative.

    That is not a hypothetical. The CVRP radial bound on the demo instance is
    roughly a seventh of any achievable tour, so reporting against it yields
    gaps in the hundreds of percent, which tells a reader nothing about how good
    the solver is. Reporting the tier alongside the number is what stops the
    tighter choice from being a fudge.
    """
    optimum, source = proven_optimum(domain)
    if optimum is not None:
        return float(optimum), f"proven optimum ({source})"

    bound, kind = lower_bound(domain)
    if bound is None:
        return (float(best_found), "best found in this demo") if best_found is not None else (None, "none available")
    if best_found is None:
        return float(bound), f"valid bound ({kind})"

    maximising = domain.sense.value == "max"
    bound_is_tighter = bound < best_found if maximising else bound > best_found
    if bound_is_tighter:
        return float(bound), f"valid bound ({kind})"
    return float(best_found), "best found in this demo (understates the true gap)"


def gap_percent(domain: ProblemDomain, value: float, ref: float | None) -> float | None:
    if ref is None or abs(ref) < 1e-12:
        return None
    if domain.sense.value == "max":
        return 100.0 * (ref - value) / abs(ref)
    return 100.0 * (value - ref) / abs(ref)


# ----------------------------------------------------------------------
# running
# ----------------------------------------------------------------------


def solve_once(build: Callable[[], ProblemDomain], solver_name: str, seed: int,
               seconds: float = DEFAULT_SECONDS, evaluations: int = 5_000_000):
    """One (solver, seed) run on a freshly built instance."""
    domain = build()
    domain.attach_heuristics()
    solver = make_solver(solver_name)
    result = solver.solve(domain, Budget(wall_seconds=seconds, evaluations=evaluations), seed=seed)
    return domain, result


def compare(
    build: Callable[[], ProblemDomain],
    solvers: Iterable[str] = DEFAULT_SOLVERS,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    seconds: float = DEFAULT_SECONDS,
) -> pd.DataFrame:
    """Run the panel and return one tidy row per solver."""
    probe = build()
    probe.attach_heuristics()
    sense = probe.sense.value

    rows = []
    for name in solvers:
        values, times, evals, feasible = [], [], [], True
        for seed in seeds:
            domain, result = solve_once(build, name, seed, seconds)
            values.append(result.best_reported)
            times.append(result.seconds)
            evals.append(result.evaluations)
            feasible &= bool(result.feasible)
        best = max(values) if sense == "max" else min(values)
        rows.append({
            "solver": name,
            "best": best,
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "evals": int(np.mean(evals)),
            "sec": float(np.mean(times)),
            "feasible": feasible,
        })

    frame = pd.DataFrame(rows)
    overall_best = frame["best"].max() if sense == "max" else frame["best"].min()
    ref, ref_kind = reference(probe, best_found=float(overall_best))
    frame["gap_%"] = frame["best"].map(lambda v: gap_percent(probe, v, ref))
    frame = frame[["solver", "best", "mean", "std", "gap_%", "evals", "sec", "feasible"]]
    frame = frame.sort_values("gap_%" if frame["gap_%"].notna().all() else "best",
                              ascending=(sense != "max") or frame["gap_%"].notna().all())
    frame.attrs["reference"] = ref
    frame.attrs["reference_kind"] = ref_kind
    frame.attrs["sense"] = sense
    return frame


def report(frame: pd.DataFrame, note: str = "") -> None:
    section("Solver comparison")
    ref, kind = frame.attrs.get("reference"), frame.attrs.get("reference_kind")
    if ref is not None:
        print(f"  Reference: {ref:,.2f}   [{kind}]")
    else:
        print(f"  Reference: {kind}")
    print()
    table(frame.assign(**{"gap_%": frame["gap_%"].map(
        lambda v: "n/a" if pd.isna(v) else f"{v:.2f}")}))
    if note:
        print(f"\n  {note}")


def checks(items: Sequence[tuple[str, bool]]) -> bool:
    """Print and enforce the demo's correctness assertions.

    Every demo ends here. A demo that prints a number without checking that the
    number describes a feasible solution, and that it does not beat a proven
    optimum, is a demo that cannot tell success from a bug. Two such bugs were
    found in this project by exactly these checks.
    """
    section("Verification")
    ok = True
    for label, passed in items:
        print(f"  [{'PASS' if passed else 'FAIL'}]  {label}")
        ok &= bool(passed)
    if not ok:
        raise AssertionError("a demo verification check failed")
    return ok


def scaling_probe(
    problem: str,
    sizes: Sequence[int],
    solvers: Iterable[str] = ("ils", "alns", "uphh"),
    seconds: float = DEFAULT_SECONDS,
    seed: int = 11,
    **spec_kwargs,
) -> pd.DataFrame:
    """Re-run a small panel at increasing n, using the seeded generators.

    The first parameter is named ``problem`` rather than ``family`` because
    ``family`` is itself a generator keyword for bin packing, and the collision
    silently swallowed the caller's argument.

    The sample instance is small enough that every solver usually finds the same
    answer, which demonstrates correctness but hides the differences between
    them. This is the part of each demo that speaks to the actual research
    question: algorithms do not differ much on easy instances, they differ in
    where they stop coping. Reported as percentage gap to the best available
    reference at each size, so the numbers are comparable down a column.
    """
    from colimits.bench.registry import make_instance

    extra = "".join(f",{k}={v}" for k, v in spec_kwargs.items())
    rows = []
    for n in sizes:
        spec = f"{problem}:n={n},seed={seed}{extra}"
        probe = make_instance(spec)
        maximising = probe.sense.value == "max"
        for name in solvers:
            domain = make_instance(spec)
            solver = make_solver(name)
            result = solver.solve(domain, Budget(wall_seconds=seconds, evaluations=5_000_000), seed=seed)
            rows.append({
                "n": probe.size,
                "solver": name,
                "objective": result.best_reported,
                "maximising": maximising,
            })
    frame = pd.DataFrame(rows)
    # Express each result as a percentage behind the best solver at that size.
    # This is deliberately independent of any bound: several domains have bounds
    # far too loose to support an absolute reading, and the question the probe
    # answers is whether the solvers separate as n grows, not how far each sits
    # from optimality.
    def _behind(group: pd.DataFrame) -> pd.Series:
        maximise = bool(group["maximising"].iloc[0])
        best = group["objective"].max() if maximise else group["objective"].min()
        denom = abs(best) if abs(best) > 1e-12 else 1.0
        delta = (best - group["objective"]) if maximise else (group["objective"] - best)
        return 100.0 * delta / denom
    frame["behind_best_%"] = frame.groupby("n", group_keys=False).apply(_behind)
    return frame


def report_scaling(frame: pd.DataFrame, note: str = "") -> None:
    section("Scaling probe: do the solvers separate as the instance grows?")
    if frame.empty:
        print("  (no data)")
        return
    print("  Objective reached at each size")
    with pd.option_context("display.float_format", "{:,.1f}".format):
        print(frame.pivot(index="n", columns="solver", values="objective").to_string())
    print("\n  Percentage behind the best solver at that size")
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(frame.pivot(index="n", columns="solver", values="behind_best_%").to_string())
    print("\n  Measured within each row, not against a bound: several domains have bounds too")
    print("  loose to support an absolute reading. A spread that widens down the table means")
    print("  the choice of algorithm starts to matter at that scale.")
    if note:
        print(f"\n  {note}")


def save(name: str, frame: pd.DataFrame) -> Path:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"\n  results written to demos/outputs/{path.name}")
    return path


def best_solution(build: Callable[[], ProblemDomain], solver_name: str = "uphh",
                  seed: int = 1, seconds: float = DEFAULT_SECONDS):
    """Run one solver and hand back the domain plus the solution object.

    Used by the demos that want to show the actual answer (the routes, the bin
    loads, the chosen items) rather than only its objective value.
    """
    domain, result = solve_once(build, solver_name, seed, seconds)
    return domain, result
