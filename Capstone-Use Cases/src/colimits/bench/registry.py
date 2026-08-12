"""Named registries for solvers and instances.

One place that maps a string to a constructed object, so that experiments can be
described entirely by configuration and re-run from a results file without any
code. Every row of every results table carries the exact solver name and
instance specification needed to regenerate it.
"""

from __future__ import annotations

from typing import Any

from ..algorithms.base import Solver
from ..algorithms.exact import CPSATSolver, KnapsackDP
from ..algorithms.metaheuristics import BASELINE_SOLVERS
from ..core.domain import ProblemDomain
from ..hyper.uphh import UPHH, UPHH_VARIANTS
from ..instances.generators import GENERATORS

__all__ = ["make_solver", "make_instance", "list_solvers", "list_families", "parse_instance_spec"]

_EXACT = {
    "exact.knapsack_dp": KnapsackDP,
    "exact.cpsat": CPSATSolver,
}


def list_solvers() -> list[str]:
    return sorted(list(BASELINE_SOLVERS) + list(UPHH_VARIANTS) + list(_EXACT))


def list_families() -> list[str]:
    return sorted(GENERATORS)


def make_solver(name: str, **overrides: Any) -> Solver:
    """Build a solver from its registry name.

    UPHH variants are the same class with different flags, which is what makes
    the ablation honest: no variant gets a different implementation, only a
    different configuration.
    """
    if name in UPHH_VARIANTS:
        params = dict(UPHH_VARIANTS[name])
        params.update(overrides)
        solver = UPHH(**params)
        solver.name = name
        return solver
    if name in BASELINE_SOLVERS:
        return BASELINE_SOLVERS[name](**overrides)
    if name in _EXACT:
        return _EXACT[name](**overrides)
    raise KeyError(f"unknown solver {name!r}; known: {', '.join(list_solvers())}")


def parse_instance_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """Parse ``family:key=value,key=value`` into a generator call.

    Values are coerced to int, then float, then left as strings, so
    ``tsp:n=500,seed=3,structure=clustered`` needs no quoting or escaping
    anywhere in a shell command or a config file.
    """
    if ":" not in spec:
        return spec, {}
    family, rest = spec.split(":", 1)
    kwargs: dict[str, Any] = {}
    for part in rest.split(","):
        if not part.strip():
            continue
        key, _, value = part.partition("=")
        key, value = key.strip(), value.strip()
        for cast in (int, float):
            try:
                kwargs[key] = cast(value)
                break
            except ValueError:
                continue
        else:
            kwargs[key] = {"true": True, "false": False}.get(value.lower(), value)
    return family, kwargs


def make_instance(spec: str, n: int | None = None, seed: int | None = None) -> ProblemDomain:
    """Build a generated instance from a spec string."""
    family, kwargs = parse_instance_spec(spec)
    if family not in GENERATORS:
        raise KeyError(f"unknown family {family!r}; known: {', '.join(list_families())}")
    if n is not None:
        kwargs.setdefault("n", n)
    if seed is not None:
        kwargs.setdefault("seed", seed)
    kwargs.setdefault("n", 100)
    kwargs.setdefault("seed", 0)
    domain = GENERATORS[family](**kwargs)
    domain.attach_heuristics()
    return domain
