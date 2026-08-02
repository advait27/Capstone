"""Scheduling domains: permutation flow shop and job shop.

Both minimise makespan and both use the permutation encoding, but they differ in
a way that matters a great deal to a search algorithm.

In the flow shop a permutation *is* the solution: every ordering is feasible and
decoding is a simple O(n*m) recursion. In the job shop a permutation is only a
*priority list*; decoding resolves machine conflicts and the mapping from
orderings to schedules is many-to-one. Two very different permutations can decode
to identical schedules, which creates large neutral plateaus that defeat any
local search relying on strictly improving moves.

Having both in the study separates "this algorithm struggles with scheduling"
from "this algorithm struggles with neutrality".
"""

from __future__ import annotations

import numpy as np

from ..core.domain import ProblemDomain, Sense
from ..core.rng import Rng
from ..core.solution import Encoding, PermutationSolution
from ..ops.permutation import permutation_heuristics

__all__ = ["PFSPDomain", "JSSPDomain"]


# ======================================================================
# Permutation flow shop
# ======================================================================


class PFSPDomain(ProblemDomain):
    """Permutation flow shop, makespan objective (Taillard-style instances)."""

    name = "pfsp"
    encoding = Encoding.PERMUTATION
    sense = Sense.MIN

    def __init__(self, instance_id: str, times: np.ndarray, best_known: float | None = None) -> None:
        times = np.asarray(times, dtype=np.float64)
        super().__init__(instance_id, times.shape[0], best_known)
        self.times = times  # (n_jobs, n_machines)
        self.n_jobs, self.n_machines = times.shape

    def random_solution(self, rng: Rng) -> PermutationSolution:
        return PermutationSolution(rng.permutation(self.n_jobs).astype(np.int32))

    def _makespan(self, order: np.ndarray) -> float:
        """Makespan by a prefix-max reformulation of the flow-shop recursion.

        The textbook recursion ``C[i][j] = max(C[i-1][j], C[i][j-1]) + p[i][j]``
        is sequential in both indices, and evaluating it with two Python loops
        costs O(n*m) interpreted operations. At n = 400 that is milliseconds per
        evaluation, which would cap the flow shop at a few hundred evaluations
        per second and make every result about it a statement about Python
        rather than about the algorithm.

        Unrolling the recursion along the job axis gives

            C[i][j] = max over k <= i of ( C[k][j-1] + sum of p[k..i][j] )

        which, after subtracting the running total, is a plain cumulative
        maximum. One pass per machine over vectorised arrays of length n
        replaces the double loop, leaving only ``m`` numpy calls per evaluation.
        """
        p = self.times[order]  # (n, m)
        prev_col = np.zeros(p.shape[0], dtype=np.float64)
        for j in range(p.shape[1]):
            column = p[:, j]
            cum = np.cumsum(column)
            shifted = cum - column  # cumulative sum strictly before each job
            prev_col = cum + np.maximum.accumulate(prev_col - shifted)
        return float(prev_col[-1])

    def evaluate(self, solution: PermutationSolution) -> float:
        return self._makespan(solution.perm)

    def greedy_solution(self, rng: Rng) -> PermutationSolution:
        """NEH construction, still the reference constructive heuristic for PFSP.

        Jobs are inserted in decreasing order of total processing time, each one
        placed at whichever position of the partial sequence minimises the
        partial makespan.

        Full NEH tries every position, costing O(n^2) makespan evaluations. Past
        a few hundred jobs that construction alone would consume the entire time
        budget, so above ``position_cap`` jobs the candidate positions are
        thinned to an evenly spaced subset plus the sequence ends. The
        truncation is recorded on the domain rather than hidden, because a
        weakened starting heuristic is exactly the kind of detail that would
        otherwise silently explain a scaling result.
        """
        totals = self.times.sum(axis=1)
        order = np.argsort(-totals)
        seq: list[int] = [int(order[0])]
        # Keep the construction to roughly a fixed number of makespan
        # evaluations regardless of n, so NEH never swallows the time budget it
        # is supposed to be handing a good start to.
        cap = int(getattr(self, "position_cap", 0)) or max(6, min(64, 3000 // max(1, self.n_jobs)))
        self.neh_truncated = self.n_jobs > cap

        for job in order[1:]:
            positions = range(len(seq) + 1)
            if len(seq) + 1 > cap:
                step = max(1, (len(seq) + 1) // cap)
                positions = sorted({0, len(seq)} | set(range(0, len(seq) + 1, step)))
            best_seq, best_val = None, float("inf")
            for pos in positions:
                cand = seq[:pos] + [int(job)] + seq[pos:]
                val = self._makespan(np.asarray(cand, dtype=np.int32))
                if val < best_val:
                    best_val, best_seq = val, cand
            seq = best_seq
        self.charge(min(self.n_jobs, cap) * self.n_jobs / 2.0)
        return PermutationSolution(np.asarray(seq, dtype=np.int32))

    def is_feasible(self, solution: PermutationSolution) -> bool:
        return np.array_equal(np.sort(solution.perm), np.arange(self.n_jobs))

    def build_heuristics(self):
        return permutation_heuristics(include_crossover=True)


# ======================================================================
# Job shop
# ======================================================================


class JSSPDomain(ProblemDomain):
    """Job shop scheduling, makespan objective.

    Encoded with the operation-based representation of Bierwirth (1995): the
    chromosome is a sequence in which job ``j`` appears once per machine, and the
    k-th occurrence of ``j`` denotes its k-th operation. Every permutation of
    that multiset decodes to a feasible active schedule, which means no operator
    in the permutation portfolio can ever produce an invalid solution. That
    property is what lets the job shop share operators with the TSP.
    """

    name = "jssp"
    encoding = Encoding.PERMUTATION
    sense = Sense.MIN

    def __init__(
        self,
        instance_id: str,
        machines: np.ndarray,
        durations: np.ndarray,
        best_known: float | None = None,
    ) -> None:
        machines = np.asarray(machines, dtype=np.int32)
        durations = np.asarray(durations, dtype=np.float64)
        n_jobs, n_ops = machines.shape
        super().__init__(instance_id, n_jobs * n_ops, best_known)
        self.machines = machines  # (n_jobs, n_ops) machine index per operation
        self.durations = durations
        self.n_jobs = int(n_jobs)
        self.n_ops = int(n_ops)
        self.n_machines = int(machines.max()) + 1
        self._template = np.repeat(np.arange(self.n_jobs, dtype=np.int32), self.n_ops)

    def random_solution(self, rng: Rng) -> PermutationSolution:
        chrom = self._template.copy()
        rng.shuffle(chrom)
        return PermutationSolution(chrom)

    def evaluate(self, solution: PermutationSolution) -> float:
        """Decode the priority list into an active schedule and read its makespan."""
        job_next = np.zeros(self.n_jobs, dtype=np.int32)
        job_free = np.zeros(self.n_jobs, dtype=np.float64)
        machine_free = np.zeros(self.n_machines, dtype=np.float64)
        makespan = 0.0
        for j in solution.perm:
            j = int(j)
            op = int(job_next[j])
            if op >= self.n_ops:
                continue  # defensive: malformed chromosome
            m = int(self.machines[j, op])
            dur = float(self.durations[j, op])
            start = max(float(job_free[j]), float(machine_free[m]))
            end = start + dur
            job_free[j] = end
            machine_free[m] = end
            job_next[j] = op + 1
            if end > makespan:
                makespan = end
        return makespan

    def greedy_solution(self, rng: Rng) -> PermutationSolution:
        """Most-work-remaining dispatching rule.

        MWR is a strong, cheap priority rule and gives a far better starting
        point than a random chromosome, which matters because the job shop's
        neutral plateaus make early progress slow from a poor start.
        """
        remaining = self.durations.sum(axis=1).astype(np.float64)
        job_next = np.zeros(self.n_jobs, dtype=np.int32)
        chrom: list[int] = []
        for _ in range(self.n_jobs * self.n_ops):
            available = np.flatnonzero(job_next < self.n_ops)
            scores = remaining[available]
            pick = int(available[int(np.argmax(scores))])
            chrom.append(pick)
            remaining[pick] -= float(self.durations[pick, int(job_next[pick])])
            job_next[pick] += 1
        self.charge(self.size)
        return PermutationSolution(np.asarray(chrom, dtype=np.int32))

    def is_feasible(self, solution: PermutationSolution) -> bool:
        counts = np.bincount(solution.perm, minlength=self.n_jobs)
        return bool(np.all(counts == self.n_ops)) and solution.perm.size == self.size

    def build_heuristics(self):
        # PMX assumes distinct elements and would corrupt the multiset encoding;
        # order crossover handles multiplicities correctly, so only OX is kept.
        hs = permutation_heuristics(include_crossover=True)
        return [h for h in hs if h.name != "perm.x.pmx"]
