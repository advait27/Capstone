"""Budget accounting.

Comparing a depth-first branch-and-bound against a population metaheuristic is
only meaningful if both are stopped by the same rule. This module defines that
rule once and every solver in the repository obeys it.

Two budget currencies are supported and enforced simultaneously:

``wall_seconds``
    Real elapsed time. This is what practitioners actually care about and what
    the published literature reports, but it is machine dependent.

``evaluations``
    Number of objective evaluations charged to the search. Machine independent
    and therefore the currency used for any claim that must survive being run on
    different hardware.

A run stops as soon as *either* limit is reached. Reporting both lets the
analysis separate "this algorithm is slow" from "this algorithm needs more
samples of the search space".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

__all__ = ["Budget", "BudgetExhausted"]


class BudgetExhausted(RuntimeError):
    """Raised by solvers that unwind via exception rather than polling."""


@dataclass
class Budget:
    """Mutable budget tracker shared by a single solver run."""

    wall_seconds: float = 10.0
    evaluations: int = 10_000_000
    _start: float = field(default=0.0, init=False, repr=False)
    _evals: int = field(default=0, init=False, repr=False)
    _started: bool = field(default=False, init=False, repr=False)

    def start(self) -> "Budget":
        self._start = time.perf_counter()
        self._evals = 0
        self._started = True
        return self

    # -- accounting ---------------------------------------------------------

    def charge(self, n: int = 1) -> None:
        """Charge ``n`` objective evaluations against the budget."""
        self._evals += n

    @property
    def evaluations_used(self) -> int:
        return self._evals

    @property
    def elapsed(self) -> float:
        if not self._started:
            return 0.0
        return time.perf_counter() - self._start

    # -- termination --------------------------------------------------------

    @property
    def exhausted(self) -> bool:
        if not self._started:
            return False
        return self._evals >= self.evaluations or self.elapsed >= self.wall_seconds

    def check(self) -> None:
        if self.exhausted:
            raise BudgetExhausted

    @property
    def fraction_used(self) -> float:
        """Progress in ``[0, 1]``, taking whichever currency is further along.

        Adaptive components (cooling schedules, ruin intensity, restart
        pressure) read this instead of an iteration counter so that their
        behaviour is identical whether the run is time- or evaluation-limited.
        """
        if not self._started:
            return 0.0
        by_time = self.elapsed / self.wall_seconds if self.wall_seconds > 0 else 0.0
        by_evals = self._evals / self.evaluations if self.evaluations > 0 else 0.0
        return min(1.0, max(by_time, by_evals))

    def child(self, seconds: float) -> "Budget":
        """A sub-budget for a nested solver, capped by the remaining time."""
        remaining = max(0.0, self.wall_seconds - self.elapsed)
        return Budget(
            wall_seconds=min(seconds, remaining),
            evaluations=max(0, self.evaluations - self._evals),
        )
