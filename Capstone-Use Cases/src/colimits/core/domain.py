"""The domain barrier.

This is the central abstraction of the project. It follows the HyFlex protocol
(Ochoa et al., 2012), which the CHeSC cross-domain heuristic search competition
established as the standard way to make a solver provably problem-independent.

The contract is deliberately narrow. A solver above the barrier may:

* ask how many low-level heuristics exist and what *type* each one is;
* apply heuristic ``h`` to the solution in memory slot ``src``, writing the
  result to slot ``dst``, and receive back the resulting objective value;
* read the objective value of any slot, and copy slots around;
* set two real-valued control parameters, ``depth_of_search`` and
  ``intensity_of_mutation``.

It may *not* inspect the encoding, the instance data, the distance matrix, the
job durations, or anything else problem-specific. A solver that respects the
barrier is by construction a solver for all ten problems, not ten solvers.

That restriction is the whole point. Any performance the unified algorithm
achieves is achieved without domain knowledge, so the comparison against the
domain-specific baselines measures exactly what we want to measure: how much of
state-of-the-art performance comes from the search strategy and how much comes
from the hand-built problem insight.

Objective convention
--------------------
Everything is minimisation. Maximisation problems (knapsack profit, max-cut
weight) negate internally and report the negated value across the barrier. The
``sense`` attribute records the original direction so that reporting can flip it
back for human-readable output.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Sequence

from .rng import Rng
from .solution import Encoding, Solution

__all__ = [
    "HeuristicType",
    "Heuristic",
    "ProblemDomain",
    "Sense",
]


class Sense(str, Enum):
    MIN = "min"
    MAX = "max"


class HeuristicType(str, Enum):
    """Classification of a low-level heuristic.

    The unified algorithm uses these classes structurally. It does not need to
    know that heuristic 4 is "Or-opt with segment length 3"; it only needs to
    know that heuristic 4 is a local search, and therefore that firing it after
    a mutation is a sensible thing to do.
    """

    MUTATION = "mutation"
    """Randomising perturbation. Never guaranteed to improve."""

    RUIN_RECREATE = "ruin_recreate"
    """Destroy part of the solution and rebuild it greedily. Large steps."""

    LOCAL_SEARCH = "local_search"
    """Hill-climbing to a local optimum. Never worsens the solution."""

    CROSSOVER = "crossover"
    """Recombination of two parents into one child."""


@dataclass(frozen=True)
class Heuristic:
    """A named, typed low-level heuristic.

    ``fn`` mutates the solution it is handed, in place, and returns either the
    exact objective delta it caused (a float) or ``None`` to signal "I changed
    the solution in a way I cannot cost incrementally, please re-evaluate".
    Returning a delta where one is available is what keeps large instances
    tractable; a full CVRP evaluation is O(n) while a 2-opt delta is O(1).
    """

    name: str
    kind: HeuristicType
    fn: Callable[["ProblemDomain", Solution, Rng, float, float], float | None]
    uses_depth: bool = False
    uses_intensity: bool = False

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{self.kind.value}:{self.name}>"


class ProblemDomain:
    """Base class for every problem in the study.

    Subclasses implement four things: how to build a random solution, how to
    evaluate one from scratch, which heuristics they expose, and (optionally)
    what the best known objective value is so that gaps can be reported.
    """

    name: str = "abstract"
    encoding: Encoding
    sense: Sense = Sense.MIN

    def __init__(self, instance_id: str, size: int, best_known: float | None = None) -> None:
        self.instance_id = instance_id
        self.size = int(size)
        self.best_known = best_known
        self._memory: list[Solution | None] = [None, None]
        self._heuristics: list[Heuristic] = []
        self.depth_of_search: float = 0.2
        self.intensity_of_mutation: float = 0.2
        self._eval_count: int = 0
        self._budget = None  # set by the runner; charged on every evaluation

    # ------------------------------------------------------------------
    # subclass hooks
    # ------------------------------------------------------------------

    def random_solution(self, rng: Rng) -> Solution:  # pragma: no cover
        raise NotImplementedError

    def evaluate(self, solution: Solution) -> float:  # pragma: no cover
        """Full objective evaluation, in minimisation form."""
        raise NotImplementedError

    def build_heuristics(self) -> Sequence[Heuristic]:  # pragma: no cover
        raise NotImplementedError

    def greedy_solution(self, rng: Rng) -> Solution:
        """Domain-specific constructive start. Defaults to random."""
        return self.random_solution(rng)

    # ------------------------------------------------------------------
    # heuristic registry
    # ------------------------------------------------------------------

    def attach_heuristics(self) -> None:
        self._heuristics = list(self.build_heuristics())

    @property
    def heuristics(self) -> list[Heuristic]:
        if not self._heuristics:
            self.attach_heuristics()
        return self._heuristics

    def n_heuristics(self) -> int:
        return len(self.heuristics)

    def heuristics_of_type(self, kind: HeuristicType) -> list[int]:
        return [i for i, h in enumerate(self.heuristics) if h.kind is kind]

    def heuristic_name(self, index: int) -> str:
        return self.heuristics[index].name

    # ------------------------------------------------------------------
    # memory management
    # ------------------------------------------------------------------

    def set_memory_size(self, n: int) -> None:
        n = max(2, int(n))
        cur = self._memory
        if n <= len(cur):
            self._memory = cur[:n]
        else:
            self._memory = cur + [None] * (n - len(cur))

    @property
    def memory_size(self) -> int:
        return len(self._memory)

    def initialise_solution(self, index: int, rng: Rng, greedy: bool = False) -> float:
        sol = self.greedy_solution(rng) if greedy else self.random_solution(rng)
        self._full_evaluate(sol)
        self._memory[index] = sol
        return sol.objective

    def get_solution(self, index: int) -> Solution:
        sol = self._memory[index]
        if sol is None:
            raise IndexError(f"memory slot {index} is empty")
        return sol

    def set_solution(self, index: int, solution: Solution) -> None:
        self._memory[index] = solution

    def get_objective(self, index: int) -> float:
        sol = self.get_solution(index)
        if sol.dirty:
            self._full_evaluate(sol)
        return sol.objective

    def copy_solution(self, src: int, dst: int) -> None:
        s = self.get_solution(src)
        d = self._memory[dst]
        if d is None or type(d) is not type(s):
            self._memory[dst] = s.copy()
        else:
            d.copy_from(s)

    # ------------------------------------------------------------------
    # evaluation accounting
    # ------------------------------------------------------------------

    def bind_budget(self, budget) -> None:
        self._budget = budget

    @property
    def evaluations(self) -> int:
        return self._eval_count

    def _full_evaluate(self, solution: Solution) -> float:
        value = self.evaluate(solution)
        solution.set_objective(value)
        self._eval_count += 1
        if self._budget is not None:
            self._budget.charge(1)
        return value

    def charge(self, n: int = 1) -> None:
        """Charge partial evaluations (delta moves) against the budget.

        A delta evaluation is genuinely cheaper than a full one and charging it
        as a full evaluation would misrepresent every local search in the study.
        Operators that scan ``k`` candidate moves charge ``k / size`` of an
        evaluation, which is the honest accounting.
        """
        self._eval_count += n
        if self._budget is not None:
            self._budget.charge(n)

    # ------------------------------------------------------------------
    # the barrier
    # ------------------------------------------------------------------

    def apply_heuristic(self, index: int, src: int, dst: int, rng: Rng) -> float:
        """Apply heuristic ``index`` to slot ``src``, writing to slot ``dst``.

        Returns the objective value of the resulting solution.
        """
        h = self.heuristics[index]
        if src != dst:
            self.copy_solution(src, dst)
        sol = self.get_solution(dst)
        sol.clear_absolute()
        delta = h.fn(self, sol, rng, self.depth_of_search, self.intensity_of_mutation)
        self._settle(sol, delta)
        return sol.objective

    def _settle(self, sol: Solution, delta: float | None) -> None:
        """Reconcile the objective cache after an operator has run.

        Three cases, in priority order. A dirty cache means the operator changed
        the solution in a way it could not cost, so pay for a full evaluation.
        An absolute value means the operator already wrote the exact objective,
        so leave it alone and ignore any delta it also reported. Otherwise apply
        the reported delta incrementally.
        """
        if sol.dirty:
            self._full_evaluate(sol)
        elif sol.absolute:
            return
        elif delta is None:
            self._full_evaluate(sol)
        else:
            sol.add_delta(delta)

    def apply_crossover(self, index: int, p1: int, p2: int, dst: int, rng: Rng) -> float:
        """Apply a crossover heuristic to two parents.

        The child is seeded from ``p1``; the operator reads the second parent
        from ``self._crossover_partner``. Threading the partner through an
        attribute rather than the signature keeps every heuristic's call
        signature identical, which is what allows the unified algorithm to treat
        the whole portfolio homogeneously.
        """
        h = self.heuristics[index]
        if h.kind is not HeuristicType.CROSSOVER:
            return self.apply_heuristic(index, p1, dst, rng)
        self.copy_solution(p1, dst)
        self._crossover_partner = self.get_solution(p2)
        sol = self.get_solution(dst)
        sol.clear_absolute()
        delta = h.fn(self, sol, rng, self.depth_of_search, self.intensity_of_mutation)
        self._crossover_partner = None
        self._settle(sol, delta)
        return sol.objective

    # ------------------------------------------------------------------
    # reporting
    # ------------------------------------------------------------------

    def report_value(self, minimisation_value: float) -> float:
        """Convert an internal (minimisation) value back to problem units."""
        return -minimisation_value if self.sense is Sense.MAX else minimisation_value

    def gap_to_best_known(self, minimisation_value: float) -> float | None:
        """Relative gap in percent, or ``None`` when no reference value exists."""
        if self.best_known is None:
            return None
        bk = float(self.best_known)
        val = self.report_value(minimisation_value)
        denom = abs(bk) if abs(bk) > 1e-12 else 1.0
        if self.sense is Sense.MAX:
            return 100.0 * (bk - val) / denom
        return 100.0 * (val - bk) / denom

    def is_feasible(self, solution: Solution) -> bool:
        """Feasibility check used by the test suite as an operator invariant."""
        return True

    def __repr__(self) -> str:  # pragma: no cover
        return f"<{self.name}:{self.instance_id} n={self.size} H={self.n_heuristics()}>"
