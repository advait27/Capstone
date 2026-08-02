"""Assignment and covering domains: QAP, set cover and max-cut.

This family exists in the study because it is where metaheuristics are known to
struggle most, and a paper about limits that only benchmarks the domains where
things go well is not worth writing.

* The **QAP** has a famously rugged landscape with very low fitness-distance
  correlation. Instances above roughly n = 50 remain open after decades.
* **Set cover** is a pure covering problem whose feasible region is awkward to
  move around in; a naive bit flip usually breaks coverage.
* **Max-cut** is unconstrained and therefore easy to move around in, but has an
  enormous number of local optima and a well-understood approximation barrier.

Together they bracket the ways a search can fail: ruggedness, constraint
tightness, and sheer multiplicity of local optima.
"""

from __future__ import annotations

import numpy as np

from ..core.domain import ProblemDomain, Sense
from ..core.rng import Rng
from ..core.solution import BinarySolution, Encoding, PermutationSolution
from ..ops.binary import binary_heuristics
from ..ops.permutation import permutation_heuristics

__all__ = ["QAPDomain", "SetCoverDomain", "MaxCutDomain"]


# ======================================================================
# Quadratic assignment
# ======================================================================


class QAPDomain(ProblemDomain):
    """Quadratic assignment: minimise ``sum_ij F[i,j] * D[p[i], p[j]]``."""

    name = "qap"
    encoding = Encoding.PERMUTATION
    sense = Sense.MIN

    def __init__(
        self,
        instance_id: str,
        flow: np.ndarray,
        distance: np.ndarray,
        best_known: float | None = None,
    ) -> None:
        flow = np.asarray(flow, dtype=np.float64)
        distance = np.asarray(distance, dtype=np.float64)
        super().__init__(instance_id, flow.shape[0], best_known)
        self.flow = flow
        self.distance = distance
        self._symmetric = bool(np.allclose(flow, flow.T) and np.allclose(distance, distance.T))

    def random_solution(self, rng: Rng) -> PermutationSolution:
        return PermutationSolution(rng.permutation(self.size).astype(np.int32))

    def evaluate(self, solution: PermutationSolution) -> float:
        p = solution.perm
        return float((self.flow * self.distance[np.ix_(p, p)]).sum())

    def delta_swap(self, sol: PermutationSolution, i: int, j: int) -> float:
        """Exact O(n) delta for swapping the assignments of facilities i and j.

        This is the move evaluation that makes tabu search competitive on the
        QAP at all: recomputing the objective from scratch is O(n^2), so an O(n)
        delta buys a factor of n more moves per unit of budget. Without it the
        QAP results in this study would say more about the implementation than
        about the algorithm.
        """
        if i == j:
            return 0.0
        p = sol.perm
        F, D = self.flow, self.distance
        pi, pj = int(p[i]), int(p[j])

        delta = (
            (F[i, i] - F[j, j]) * (D[pj, pj] - D[pi, pi])
            + (F[i, j] - F[j, i]) * (D[pj, pi] - D[pi, pj])
        )
        idx = np.arange(p.size)
        mask = (idx != i) & (idx != j)
        k = idx[mask]
        pk = p[k]
        delta += float(
            (
                (F[k, i] - F[k, j]) * (D[pk, pj] - D[pk, pi])
                + (F[i, k] - F[j, k]) * (D[pj, pk] - D[pi, pk])
            ).sum()
        )
        return float(delta)

    def is_feasible(self, solution: PermutationSolution) -> bool:
        return np.array_equal(np.sort(solution.perm), np.arange(self.size))

    def build_heuristics(self):
        # The 2-opt and Or-opt operators assume a sequence semantics that the QAP
        # does not have: reversing a block of an assignment is meaningless, while
        # swapping two assignments is the natural move. Keeping only the
        # swap-based local search reflects the domain's actual neighbourhood.
        hs = permutation_heuristics(include_crossover=True)
        drop = {"perm.ls.2opt", "perm.ls.oropt", "perm.reverse"}
        return [h for h in hs if h.name not in drop]


# ======================================================================
# Set cover
# ======================================================================


class SetCoverDomain(ProblemDomain):
    """Weighted set cover: choose minimum-cost sets covering every element."""

    name = "setcover"
    encoding = Encoding.BINARY
    sense = Sense.MIN

    def __init__(
        self,
        instance_id: str,
        coverage: np.ndarray,
        costs: np.ndarray,
        best_known: float | None = None,
    ) -> None:
        coverage = np.asarray(coverage, dtype=bool)  # (n_elements, n_sets)
        costs = np.asarray(costs, dtype=np.float64)
        super().__init__(instance_id, costs.size, best_known)
        self.coverage = coverage
        self.costs = costs
        self.n_elements = int(coverage.shape[0])
        self.n_sets = int(coverage.shape[1])
        self.penalty = float(costs.sum())

    def random_solution(self, rng: Rng) -> BinarySolution:
        sol = BinarySolution(rng.generator.random(self.n_sets) < 0.3)
        self.repair(sol)
        return sol

    def greedy_solution(self, rng: Rng) -> BinarySolution:
        sol = BinarySolution(np.zeros(self.n_sets, dtype=bool))
        self.greedy_fill(sol, rng)
        return sol

    def uncovered(self, solution: BinarySolution) -> np.ndarray:
        if not solution.bits.any():
            return np.ones(self.n_elements, dtype=bool)
        return ~self.coverage[:, solution.bits].any(axis=1)

    def evaluate(self, solution: BinarySolution) -> float:
        cost = float(self.costs[solution.bits].sum())
        miss = int(self.uncovered(solution).sum())
        return cost + self.penalty * miss

    def repair(self, solution: BinarySolution) -> None:
        """Restore coverage greedily, then strip redundant sets.

        The second phase matters more than it looks. Greedy repair habitually
        leaves sets that were useful when added but became redundant once later
        sets arrived; removing them is free improvement and keeps the search
        from carrying dead weight through thousands of iterations.
        """
        self._cover_greedily(solution)
        self._strip_redundant(solution)
        solution.invalidate()

    def _cover_greedily(self, solution: BinarySolution) -> None:
        miss = self.uncovered(solution)
        while miss.any():
            gain = self.coverage[miss].sum(axis=0).astype(np.float64)
            gain[solution.bits] = 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                score = np.where(gain > 0, gain / np.maximum(self.costs, 1e-12), -np.inf)
            best = int(np.argmax(score))
            if not np.isfinite(score[best]) or gain[best] <= 0:
                break
            solution.bits[best] = True
            miss = self.uncovered(solution)
        self.charge(1)

    def _strip_redundant(self, solution: BinarySolution) -> None:
        chosen = np.flatnonzero(solution.bits)
        if chosen.size == 0:
            return
        for s in chosen[np.argsort(-self.costs[chosen])]:
            solution.bits[s] = False
            if self.uncovered(solution).any():
                solution.bits[s] = True
        self.charge(chosen.size / max(1, self.n_sets))

    def greedy_fill(self, solution: BinarySolution, rng: Rng) -> None:
        self.repair(solution)

    def removal_scores(self, solution: BinarySolution, chosen: np.ndarray) -> np.ndarray:
        """Prefer removing expensive sets that cover little that is unique."""
        cov = self.coverage[:, chosen]
        counts = cov.sum(axis=1)
        unique = np.array([int(((counts == 1) & cov[:, k]).sum()) for k in range(chosen.size)], dtype=float)
        return self.costs[chosen] / np.maximum(unique, 0.5)

    def is_feasible(self, solution: BinarySolution) -> bool:
        return not bool(self.uncovered(solution).any())

    def build_heuristics(self):
        return binary_heuristics(include_crossover=True)


# ======================================================================
# Max-cut
# ======================================================================


class MaxCutDomain(ProblemDomain):
    """Weighted max-cut: partition the vertices to maximise the cut weight.

    Stored as an adjacency structure rather than a dense matrix. Max-cut
    instances of interest (the G-set, for example) are sparse with thousands of
    vertices, and the O(degree) flip delta that sparsity permits is what allows a
    steepest-descent local search to run at all at that scale.
    """

    name = "maxcut"
    encoding = Encoding.BINARY
    sense = Sense.MAX

    def __init__(
        self,
        instance_id: str,
        n_vertices: int,
        edges: np.ndarray,
        weights: np.ndarray,
        best_known: float | None = None,
    ) -> None:
        super().__init__(instance_id, int(n_vertices), best_known)
        self.n_vertices = int(n_vertices)
        self.edges = np.asarray(edges, dtype=np.int32)  # (n_edges, 2)
        self.weights = np.asarray(weights, dtype=np.float64)
        self._adj_index, self._adj_nbr, self._adj_w = self._build_adjacency()

    def _build_adjacency(self):
        n = self.n_vertices
        src = np.concatenate([self.edges[:, 0], self.edges[:, 1]])
        dst = np.concatenate([self.edges[:, 1], self.edges[:, 0]])
        w = np.concatenate([self.weights, self.weights])
        order = np.argsort(src, kind="stable")
        src, dst, w = src[order], dst[order], w[order]
        counts = np.bincount(src, minlength=n)
        index = np.zeros(n + 1, dtype=np.int64)
        index[1:] = np.cumsum(counts)
        return index, dst, w

    def random_solution(self, rng: Rng) -> BinarySolution:
        return BinarySolution(rng.generator.random(self.n_vertices) < 0.5)

    def greedy_solution(self, rng: Rng) -> BinarySolution:
        """Assign each vertex to whichever side its placed neighbours favour."""
        bits = np.zeros(self.n_vertices, dtype=bool)
        placed = np.zeros(self.n_vertices, dtype=bool)
        for v in rng.permutation(self.n_vertices):
            v = int(v)
            lo, hi = int(self._adj_index[v]), int(self._adj_index[v + 1])
            nbr, w = self._adj_nbr[lo:hi], self._adj_w[lo:hi]
            mask = placed[nbr]
            if not mask.any():
                bits[v] = rng.random() < 0.5
            else:
                side_true = float(w[mask][bits[nbr[mask]]].sum())
                side_false = float(w[mask][~bits[nbr[mask]]].sum())
                bits[v] = side_false > side_true
            placed[v] = True
        self.charge(self.n_vertices)
        return BinarySolution(bits)

    def cut_weight(self, solution: BinarySolution) -> float:
        b = solution.bits
        crossing = b[self.edges[:, 0]] != b[self.edges[:, 1]]
        return float(self.weights[crossing].sum())

    def evaluate(self, solution: BinarySolution) -> float:
        return -self.cut_weight(solution)

    def delta_flip(self, solution: BinarySolution, i: int) -> float:
        """Change in the minimisation objective from flipping vertex ``i``.

        Cost is O(degree(i)), not O(n). Edges currently in the cut leave it and
        edges currently inside a side join it, so the cut weight changes by the
        signed sum over incident edges.
        """
        lo, hi = int(self._adj_index[i]), int(self._adj_index[i + 1])
        if lo == hi:
            return 0.0
        nbr = self._adj_nbr[lo:hi]
        w = self._adj_w[lo:hi]
        same = solution.bits[nbr] == solution.bits[i]
        delta_cut = float(w[same].sum() - w[~same].sum())
        return -delta_cut

    def is_feasible(self, solution: BinarySolution) -> bool:
        return solution.size == self.n_vertices

    def build_heuristics(self):
        # No capacity or coverage constraint means no repair, so the 1-1 exchange
        # operator has no advantage over plain flips and only costs evaluations.
        hs = binary_heuristics(include_crossover=True)
        return [h for h in hs if h.name not in {"bin.ls.swapinout", "bin.ls.greedyfill"}]
