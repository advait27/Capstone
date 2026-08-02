"""Packing domains: 0/1 knapsack and one-dimensional bin packing.

These two are the cheap end of the difficulty spectrum and they earn their place
for exactly that reason. Knapsack is solvable to proven optimality by dynamic
programming whenever the capacity is integral and moderate, and bin packing has
a trivially computable lower bound. Both therefore supply *ground truth*: on
these domains a reported gap is a real gap to the optimum, not a gap to the best
value anyone has happened to find.

Every claim the study makes about the other eight domains, where only best-known
values exist, is calibrated against what the algorithms do here where the answer
is known.
"""

from __future__ import annotations

import numpy as np

from ..core.domain import ProblemDomain, Sense
from ..core.rng import Rng
from ..core.solution import BinarySolution, Encoding, GroupingSolution
from ..ops.binary import binary_heuristics
from ..ops.grouping import grouping_heuristics

__all__ = ["KnapsackDomain", "BinPackingDomain"]


# ======================================================================
# 0/1 knapsack
# ======================================================================


class KnapsackDomain(ProblemDomain):
    """0/1 knapsack, maximising total value subject to a capacity.

    Reported externally as a maximisation; internally negated so that every
    solver in the repository only ever minimises. Infeasible vectors are
    repaired rather than penalised, because repair keeps the search inside the
    feasible region where the interesting structure lives, and because the
    repair itself (drop by worst value density) is the classic greedy rule.
    """

    name = "knapsack"
    encoding = Encoding.BINARY
    sense = Sense.MAX

    def __init__(
        self,
        instance_id: str,
        weights: np.ndarray,
        values: np.ndarray,
        capacity: float,
        best_known: float | None = None,
    ) -> None:
        weights = np.asarray(weights, dtype=np.float64)
        values = np.asarray(values, dtype=np.float64)
        super().__init__(instance_id, weights.size, best_known)
        self.weights = weights
        self.values = values
        self.capacity = float(capacity)
        self.ratio = values / np.maximum(weights, 1e-12)
        self._by_ratio = np.argsort(-self.ratio)

    def random_solution(self, rng: Rng) -> BinarySolution:
        sol = BinarySolution(rng.generator.random(self.size) < 0.5)
        self.repair(sol)
        return sol

    def greedy_solution(self, rng: Rng) -> BinarySolution:
        sol = BinarySolution(np.zeros(self.size, dtype=bool))
        self.greedy_fill(sol, rng)
        return sol

    def evaluate(self, solution: BinarySolution) -> float:
        return -float(self.values[solution.bits].sum())

    def total_weight(self, solution: BinarySolution) -> float:
        return float(self.weights[solution.bits].sum())

    # -- feasibility --------------------------------------------------

    def repair(self, solution: BinarySolution) -> None:
        """Drop the worst-density items until the pack fits."""
        w = self.total_weight(solution)
        if w <= self.capacity:
            return
        chosen = np.flatnonzero(solution.bits)
        order = chosen[np.argsort(self.ratio[chosen])]
        for i in order:
            if w <= self.capacity:
                break
            solution.bits[i] = False
            w -= float(self.weights[i])
        solution.invalidate()

    def greedy_fill(self, solution: BinarySolution, rng: Rng) -> None:
        """Add unselected items in decreasing density while they fit."""
        w = self.total_weight(solution)
        for i in self._by_ratio:
            if solution.bits[i]:
                continue
            wi = float(self.weights[i])
            if w + wi <= self.capacity:
                solution.bits[i] = True
                w += wi
        self.charge(1)
        solution.invalidate()

    def removal_scores(self, solution: BinarySolution, chosen: np.ndarray) -> np.ndarray:
        """Worst-removal scores: low density means high removal priority."""
        return -self.ratio[chosen]

    def is_feasible(self, solution: BinarySolution) -> bool:
        return self.total_weight(solution) <= self.capacity + 1e-9

    def optimal_by_dp(self, scale: int = 1) -> float | None:
        """Exact optimum via dynamic programming, when the table is affordable.

        Returns ``None`` rather than attempting a table larger than roughly
        50 million cells; on those instances the study falls back to the best
        value any algorithm found, and says so.
        """
        cap = int(round(self.capacity * scale))
        if cap <= 0 or self.size * (cap + 1) > 50_000_000:
            return None
        w = np.round(self.weights * scale).astype(np.int64)
        v = self.values
        table = np.zeros(cap + 1, dtype=np.float64)
        for i in range(self.size):
            wi = int(w[i])
            if wi <= 0 or wi > cap:
                if wi <= 0:
                    table += v[i]
                continue
            table[wi:] = np.maximum(table[wi:], table[:-wi] + v[i])
        return float(table[cap])

    def build_heuristics(self):
        return binary_heuristics(include_crossover=True)


# ======================================================================
# Bin packing
# ======================================================================


class BinPackingDomain(ProblemDomain):
    """One-dimensional bin packing, minimising the number of bins used.

    The raw bin count is a terrible objective for a local search: it is integral,
    so almost every move leaves it unchanged and the search wanders a plateau
    with no gradient. The standard remedy, used here, is Falkenauer's fitness,
    which adds a fractional term rewarding bins that are *fully* packed. Two
    solutions using the same number of bins are then distinguishable, and the
    search is pulled towards configurations from which a bin can actually be
    eliminated.
    """

    name = "binpacking"
    encoding = Encoding.GROUPING
    sense = Sense.MIN

    def __init__(
        self,
        instance_id: str,
        sizes: np.ndarray,
        capacity: float,
        best_known: float | None = None,
    ) -> None:
        sizes = np.asarray(sizes, dtype=np.float64)
        super().__init__(instance_id, sizes.size, best_known)
        self.sizes = sizes
        self.capacity = float(capacity)
        self.lower_bound = int(np.ceil(sizes.sum() / self.capacity))

    def item_size(self, i: int) -> float:
        return float(self.sizes[i])

    def _loads(self, solution: GroupingSolution) -> np.ndarray:
        return np.bincount(solution.assign, weights=self.sizes, minlength=max(1, solution.n_groups))

    def can_place(self, solution: GroupingSolution, item: int, group: int) -> bool:
        if group >= solution.n_groups:
            return True
        load = float(self.sizes[(solution.assign == group)].sum())
        if solution.assign[item] == group:
            return True
        return load + float(self.sizes[item]) <= self.capacity + 1e-9

    def group_slack(self, solution: GroupingSolution, group: int) -> float:
        load = float(self.sizes[(solution.assign == group)].sum())
        return self.capacity - load

    def random_solution(self, rng: Rng) -> GroupingSolution:
        order = rng.permutation(self.size)
        return self._first_fit(order)

    def greedy_solution(self, rng: Rng) -> GroupingSolution:
        """First-fit decreasing, the classic 11/9-approximation."""
        order = np.argsort(-self.sizes)
        self.charge(self.size)
        return self._first_fit(order)

    def _first_fit(self, order: np.ndarray) -> GroupingSolution:
        assign = np.full(self.size, -1, dtype=np.int32)
        loads: list[float] = []
        for item in order:
            s = float(self.sizes[item])
            placed = False
            for g, load in enumerate(loads):
                if load + s <= self.capacity + 1e-9:
                    assign[item] = g
                    loads[g] = load + s
                    placed = True
                    break
            if not placed:
                assign[item] = len(loads)
                loads.append(s)
        sol = GroupingSolution(assign, len(loads))
        sol.compact()
        return sol

    def evaluate(self, solution: GroupingSolution) -> float:
        """Falkenauer fitness in minimisation form, plus an overflow penalty."""
        solution.compact()
        loads = self._loads(solution)
        n_bins = int(solution.n_groups)
        if n_bins == 0:
            return 0.0
        fill = np.clip(loads / self.capacity, 0.0, None)
        falkenauer = float((np.minimum(fill, 1.0) ** 2).sum() / n_bins)
        overflow = float(np.maximum(loads - self.capacity, 0.0).sum())
        return n_bins + (1.0 - falkenauer) + 10.0 * overflow / self.capacity

    def bins_used(self, solution: GroupingSolution) -> int:
        solution.compact()
        return int(solution.n_groups)

    def is_feasible(self, solution: GroupingSolution) -> bool:
        loads = self._loads(solution)
        return bool(np.all(loads <= self.capacity + 1e-9))

    def build_heuristics(self):
        return grouping_heuristics(include_crossover=True)
