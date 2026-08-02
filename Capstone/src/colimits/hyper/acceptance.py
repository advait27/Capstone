"""Acceptance criteria.

Choosing which operator to fire is only half of a hyper-heuristic. The other
half is deciding whether to keep the result, and the literature is unambiguous
that the acceptance criterion matters at least as much as the selection policy.

The criteria here span the full range from strictest to loosest, and every one
of them is *scale-free*: none contains a constant that would need to be retuned
when moving from a knapsack whose objective is in the thousands to a QAP whose
objective is in the hundreds of millions. Scale invariance is what allows the
same configuration to run on all ten domains, and getting it wrong is the most
common reason a cross-domain algorithm silently degenerates into either a hill
climber or a random walk on some subset of its domains.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from ..core.rng import Rng

__all__ = [
    "AcceptanceCriterion",
    "ImprovingOnly",
    "EqualOrBetter",
    "LateAcceptance",
    "Metropolis",
    "GreatDeluge",
    "RecordToRecord",
    "ACCEPTANCE_CRITERIA",
]


class AcceptanceCriterion:
    """Decide whether to move from ``current`` to ``candidate``."""

    name = "abstract"

    def __init__(self, **params) -> None:
        self.params = params

    def reset(self, initial: float) -> None:
        """Re-initialise any internal state from a starting objective value."""

    def accept(self, current: float, candidate: float, best: float, progress: float, rng: Rng) -> bool:
        raise NotImplementedError  # pragma: no cover

    def observe(self, accepted_value: float) -> None:
        """Record the value the search actually holds after a decision."""


class ImprovingOnly(AcceptanceCriterion):
    """Strict descent. Fast, and reliably stuck."""

    name = "improving"

    def accept(self, current: float, candidate: float, best: float, progress: float, rng: Rng) -> bool:
        return candidate < current - 1e-12


class EqualOrBetter(AcceptanceCriterion):
    """Descent that also accepts equal-cost moves.

    On problems with large neutral plateaus, chiefly the job shop and bin
    packing, accepting sideways moves is the difference between a search that
    drifts across the plateau towards an exit and one that sits on it until the
    budget runs out.
    """

    name = "equal_or_better"

    def accept(self, current: float, candidate: float, best: float, progress: float, rng: Rng) -> bool:
        return candidate <= current + 1e-12


class LateAcceptance(AcceptanceCriterion):
    """Late acceptance hill climbing (Burke and Bykov, 2017).

    Compare against the objective value from ``L`` iterations ago rather than
    the current one. The history list is the only parameter, it needs no
    temperature schedule, and it adapts to the objective scale automatically
    because the comparison is always against a value the search itself produced.
    That combination makes it the strongest default for a cross-domain solver.
    """

    name = "lahc"

    def __init__(self, length: int = 50, **params) -> None:
        super().__init__(length=length, **params)
        self.length = int(length)
        self.history: deque[float] = deque(maxlen=self.length)
        self._pos = 0

    def reset(self, initial: float) -> None:
        self.history = deque([initial] * self.length, maxlen=self.length)
        self._pos = 0

    def accept(self, current: float, candidate: float, best: float, progress: float, rng: Rng) -> bool:
        if not self.history:
            self.reset(current)
        reference = self.history[self._pos % len(self.history)]
        return candidate <= reference + 1e-12 or candidate <= current + 1e-12

    def observe(self, accepted_value: float) -> None:
        if not self.history:
            self.history = deque([accepted_value] * self.length, maxlen=self.length)
        idx = self._pos % len(self.history)
        if accepted_value < self.history[idx]:
            self.history[idx] = accepted_value
        self._pos += 1


class Metropolis(AcceptanceCriterion):
    """Simulated-annealing acceptance with a self-calibrating temperature.

    The temperature is anchored to a running estimate of the typical uphill step
    size rather than to an absolute constant, so the same criterion behaves
    identically whether objective values differ by 0.01 or by 10 million.
    """

    name = "metropolis"

    def __init__(self, start_ratio: float = 0.5, end_ratio: float = 0.001, **params) -> None:
        super().__init__(start_ratio=start_ratio, end_ratio=end_ratio, **params)
        self.start_ratio = float(start_ratio)
        self.end_ratio = float(end_ratio)
        self._scale = 1.0
        self._samples = 0

    def reset(self, initial: float) -> None:
        self._scale = max(1e-9, abs(initial) * 0.01)
        self._samples = 0

    def accept(self, current: float, candidate: float, best: float, progress: float, rng: Rng) -> bool:
        delta = candidate - current
        if delta <= 0:
            return True
        # Track the mean uphill step so the temperature stays commensurate.
        self._samples += 1
        self._scale += (delta - self._scale) / min(self._samples, 200)
        ratio = self.start_ratio * (self.end_ratio / self.start_ratio) ** min(1.0, progress)
        temp = max(1e-12, self._scale * ratio)
        return rng.random() < math.exp(-delta / temp)


class GreatDeluge(AcceptanceCriterion):
    """Great deluge: accept anything below a steadily falling water level.

    The level descends from the initial objective towards the incumbent best in
    proportion to elapsed budget, which converts the criterion from permissive
    to strict over the course of a run without any temperature arithmetic.
    """

    name = "deluge"

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self._initial = None

    def reset(self, initial: float) -> None:
        self._initial = float(initial)

    def accept(self, current: float, candidate: float, best: float, progress: float, rng: Rng) -> bool:
        if self._initial is None:
            self.reset(current)
        level = best + (self._initial - best) * max(0.0, 1.0 - progress)
        return candidate <= level + 1e-12


class RecordToRecord(AcceptanceCriterion):
    """Accept anything within a shrinking relative deviation of the record.

    The deviation is relative, which keeps it scale free, and it shrinks with
    progress so the search intensifies towards the end of the budget without
    ever needing to know the objective's magnitude.
    """

    name = "rrt"

    def __init__(self, deviation: float = 0.05, **params) -> None:
        super().__init__(deviation=deviation, **params)
        self.deviation = float(deviation)

    def accept(self, current: float, candidate: float, best: float, progress: float, rng: Rng) -> bool:
        dev = self.deviation * (1.0 - 0.9 * min(1.0, progress))
        threshold = best + dev * max(abs(best), 1e-9)
        return candidate <= threshold + 1e-12


ACCEPTANCE_CRITERIA = {
    "improving": ImprovingOnly,
    "equal_or_better": EqualOrBetter,
    "lahc": LateAcceptance,
    "metropolis": Metropolis,
    "deluge": GreatDeluge,
    "rrt": RecordToRecord,
}
