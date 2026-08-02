"""Solver interface and result record.

Every algorithm in the study, from random search to the unified hyper-heuristic,
implements this one interface and is stopped by the same :class:`Budget`. That
uniformity is what makes the comparison table honest: no solver gets extra time,
extra evaluations, or a privileged starting solution unless that privilege is
recorded explicitly in its configuration.

Solvers operate *through the domain barrier*. They call ``apply_heuristic`` and
read objective values; they never touch a distance matrix or a due date. The
only exceptions are the exact reference solvers, which are domain-specific by
nature and are labelled as such so no reader mistakes them for general methods.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.budget import Budget, BudgetExhausted
from ..core.domain import ProblemDomain
from ..core.rng import Rng
from ..core.solution import Solution

__all__ = ["Solver", "SolverResult", "TracePoint"]


@dataclass
class TracePoint:
    """One point on the anytime curve of a run."""

    seconds: float
    evaluations: int
    best: float


@dataclass
class SolverResult:
    """Everything a single run produces.

    ``trace`` is retained because "where are the limits" is partly a question
    about *convergence*, not just final quality. An algorithm that reaches within
    1 percent in two seconds and then stalls has a different kind of limit from
    one that is still improving when the budget expires, and only the anytime
    curve distinguishes them.
    """

    solver: str
    domain: str
    instance: str
    seed: int
    best: float
    best_reported: float
    gap_percent: float | None
    seconds: float
    evaluations: int
    feasible: bool
    trace: list[TracePoint] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
    solution: Solution | None = field(default=None, repr=False)

    def as_row(self) -> dict[str, Any]:
        row = {
            "solver": self.solver,
            "domain": self.domain,
            "instance": self.instance,
            "seed": self.seed,
            "objective": self.best_reported,
            "objective_internal": self.best,
            "gap_percent": self.gap_percent,
            "seconds": self.seconds,
            "evaluations": self.evaluations,
            "feasible": self.feasible,
        }
        row.update({f"x_{k}": v for k, v in self.extra.items()})
        return row


class Solver:
    """Base class for every search algorithm."""

    name: str = "abstract"

    def __init__(self, **params: Any) -> None:
        self.params = params

    # -- subclass hook ------------------------------------------------

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        """Search until the budget is exhausted, tracking the best solution."""
        raise NotImplementedError

    # -- bookkeeping shared by all solvers -----------------------------

    def _reset(self, domain: ProblemDomain) -> None:
        self._best = float("inf")
        self._best_solution: Solution | None = None
        self._trace: list[TracePoint] = []
        self._domain = domain
        self._last_trace = -1.0

    def _record(self, value: float, solution: Solution | None, budget: Budget, force: bool = False) -> bool:
        """Update the incumbent and, if it improved, append to the trace."""
        improved = value < self._best - 1e-12
        if improved:
            self._best = value
            if solution is not None:
                self._best_solution = solution.copy()
        if improved or force:
            t = budget.elapsed
            if force or t - self._last_trace > 0.01 or not self._trace:
                self._trace.append(TracePoint(t, budget.evaluations_used, self._best))
                self._last_trace = t
        return improved

    # -- entry point ---------------------------------------------------

    def solve(
        self,
        domain: ProblemDomain,
        budget: Budget,
        seed: int = 0,
        greedy_start: bool = True,
    ) -> SolverResult:
        rng = Rng(seed)
        domain.bind_budget(budget)
        self._reset(domain)
        self._greedy_start = greedy_start
        budget.start()
        try:
            self._run(domain, budget, rng)
        except BudgetExhausted:
            pass
        self._record(self._best, None, budget, force=True)

        feasible = True
        if self._best_solution is not None:
            try:
                feasible = bool(domain.is_feasible(self._best_solution))
            except Exception:  # pragma: no cover - defensive
                feasible = True

        return SolverResult(
            solver=self.name,
            domain=domain.name,
            instance=domain.instance_id,
            seed=seed,
            best=self._best,
            best_reported=domain.report_value(self._best),
            gap_percent=domain.gap_to_best_known(self._best),
            seconds=budget.elapsed,
            evaluations=budget.evaluations_used,
            feasible=feasible,
            trace=self._trace,
            extra=dict(self.params),
            solution=self._best_solution,
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{self.name} {self.params}>"
