"""Solution encodings.

Ten problems are studied. They do not need ten encodings. Collapsing them onto
four encoding families is what makes a single unified algorithm possible at all:
an operator written for a permutation works unchanged on TSP, on flow-shop, on
job-shop and on QAP, because at the level of the encoding those problems *are*
the same object under different objectives.

The four families:

``PermutationSolution``
    An ordering of ``n`` items. Covers TSP, PFSP, QAP directly, and JSSP via the
    standard operation-based encoding (each job repeated once per machine, so
    every permutation of the multiset decodes to a feasible schedule).

``BinarySolution``
    A subset indicator over ``n`` items. Covers 0/1 knapsack, set cover, and
    max-cut (where the bit selects the side of the partition).

``GroupingSolution``
    A partition of ``n`` items into an open number of groups. Covers bin
    packing, where the number of bins is itself part of the decision.

``RouteSetSolution``
    A set of sequences over a shared customer pool, plus an implicit depot.
    Covers CVRP and VRPTW, where both the assignment to vehicles and the order
    within a vehicle matter.

Every solution caches its objective value. ``invalidate`` marks the cache dirty;
domains re-evaluate lazily. Operators that can compute an exact delta update the
cache directly and never pay for a full evaluation.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

__all__ = [
    "Encoding",
    "Solution",
    "PermutationSolution",
    "BinarySolution",
    "GroupingSolution",
    "RouteSetSolution",
]


class Encoding(str, Enum):
    PERMUTATION = "permutation"
    BINARY = "binary"
    GROUPING = "grouping"
    ROUTES = "routes"


class Solution:
    """Base class: an encoding plus a cached objective value."""

    encoding: Encoding

    __slots__ = ("_objective", "_dirty", "_absolute")

    def __init__(self) -> None:
        self._objective = float("inf")
        self._dirty = True
        self._absolute = False

    # -- objective cache ----------------------------------------------------

    @property
    def objective(self) -> float:
        return self._objective

    @property
    def dirty(self) -> bool:
        return self._dirty

    @property
    def absolute(self) -> bool:
        """True when an exact objective was written since the last barrier call.

        Local searches that cannot cost their moves incrementally end up knowing
        the exact final objective anyway, because they evaluated it in full to
        decide the last move. They record it with :meth:`set_objective`, which
        raises this flag. The barrier then knows not to also apply the delta the
        operator reports, which would otherwise be counted twice and manufacture
        objective values better than the true optimum.
        """
        return self._absolute

    def set_objective(self, value: float) -> None:
        self._objective = float(value)
        self._dirty = False
        self._absolute = True

    def add_delta(self, delta: float) -> None:
        """Apply an exact incremental change to the cached objective."""
        self._objective += float(delta)
        self._dirty = False

    def clear_absolute(self) -> None:
        self._absolute = False

    def invalidate(self) -> None:
        self._dirty = True
        self._absolute = False

    # -- interface ----------------------------------------------------------

    def copy(self) -> "Solution":  # pragma: no cover - overridden
        raise NotImplementedError

    def copy_from(self, other: "Solution") -> None:  # pragma: no cover
        raise NotImplementedError

    @property
    def size(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError


class PermutationSolution(Solution):
    """An ordering ``perm`` of the integers ``0 .. n-1`` (or of a multiset)."""

    encoding = Encoding.PERMUTATION

    __slots__ = ("perm",)

    def __init__(self, perm: np.ndarray) -> None:
        super().__init__()
        self.perm = np.asarray(perm, dtype=np.int32)

    @property
    def size(self) -> int:
        return int(self.perm.size)

    def copy(self) -> "PermutationSolution":
        s = PermutationSolution(self.perm.copy())
        s._objective, s._dirty, s._absolute = self._objective, self._dirty, self._absolute
        return s

    def copy_from(self, other: "PermutationSolution") -> None:
        if self.perm.size == other.perm.size:
            np.copyto(self.perm, other.perm)
        else:
            self.perm = other.perm.copy()
        self._objective, self._dirty, self._absolute = other._objective, other._dirty, other._absolute

    def __repr__(self) -> str:  # pragma: no cover
        return f"Perm(n={self.size}, f={self._objective:.4f})"


class BinarySolution(Solution):
    """A 0/1 indicator vector ``bits`` of length ``n``."""

    encoding = Encoding.BINARY

    __slots__ = ("bits",)

    def __init__(self, bits: np.ndarray) -> None:
        super().__init__()
        self.bits = np.asarray(bits, dtype=bool)

    @property
    def size(self) -> int:
        return int(self.bits.size)

    @property
    def cardinality(self) -> int:
        return int(np.count_nonzero(self.bits))

    def copy(self) -> "BinarySolution":
        s = BinarySolution(self.bits.copy())
        s._objective, s._dirty, s._absolute = self._objective, self._dirty, self._absolute
        return s

    def copy_from(self, other: "BinarySolution") -> None:
        if self.bits.size == other.bits.size:
            np.copyto(self.bits, other.bits)
        else:
            self.bits = other.bits.copy()
        self._objective, self._dirty, self._absolute = other._objective, other._dirty, other._absolute

    def __repr__(self) -> str:  # pragma: no cover
        return f"Bits(n={self.size}, k={self.cardinality}, f={self._objective:.4f})"


class GroupingSolution(Solution):
    """A partition: ``assign[i]`` is the group index of item ``i``.

    Group indices are kept dense (``0 .. n_groups-1``) by :meth:`compact`, which
    every grouping operator calls after it may have emptied a group. Keeping the
    labelling canonical matters because bin packing's objective counts groups.
    """

    encoding = Encoding.GROUPING

    __slots__ = ("assign", "n_groups")

    def __init__(self, assign: np.ndarray, n_groups: int | None = None) -> None:
        super().__init__()
        self.assign = np.asarray(assign, dtype=np.int32)
        self.n_groups = int(n_groups if n_groups is not None else (self.assign.max() + 1 if self.assign.size else 0))

    @property
    def size(self) -> int:
        return int(self.assign.size)

    def groups(self) -> list[list[int]]:
        out: list[list[int]] = [[] for _ in range(self.n_groups)]
        for i, g in enumerate(self.assign):
            out[int(g)].append(i)
        return out

    def compact(self) -> None:
        """Renumber groups so that labels are contiguous and empties vanish.

        Items marked ``-1`` are unassigned and stay that way. Ruin operators
        detach items before rebuilding, so compaction has to survive a partially
        assigned solution without silently folding the sentinel into a real
        group.
        """
        assigned = self.assign >= 0
        if not assigned.any():
            self.n_groups = 0
            return
        used = np.unique(self.assign[assigned])
        if used.size == self.n_groups and int(used.max()) == self.n_groups - 1:
            return
        remap = np.full(int(used.max()) + 1, -1, dtype=np.int32)
        remap[used] = np.arange(used.size, dtype=np.int32)
        out = self.assign.copy()
        out[assigned] = remap[self.assign[assigned]]
        self.assign = out
        self.n_groups = int(used.size)

    def copy(self) -> "GroupingSolution":
        s = GroupingSolution(self.assign.copy(), self.n_groups)
        s._objective, s._dirty, s._absolute = self._objective, self._dirty, self._absolute
        return s

    def copy_from(self, other: "GroupingSolution") -> None:
        if self.assign.size == other.assign.size:
            np.copyto(self.assign, other.assign)
        else:
            self.assign = other.assign.copy()
        self.n_groups = other.n_groups
        self._objective, self._dirty, self._absolute = other._objective, other._dirty, other._absolute

    def __repr__(self) -> str:  # pragma: no cover
        return f"Group(n={self.size}, g={self.n_groups}, f={self._objective:.4f})"


class RouteSetSolution(Solution):
    """A list of routes over customers ``1 .. n`` with depot ``0`` implicit.

    Each route is a Python list of customer indices in visiting order. Empty
    routes are dropped by :meth:`prune`. Unlike the array encodings this one is
    deliberately a list of lists: routing operators do a great deal of splicing
    at arbitrary positions, and the array version of that is slower and far
    harder to read.
    """

    encoding = Encoding.ROUTES

    __slots__ = ("routes", "n_customers")

    def __init__(self, routes: list[list[int]], n_customers: int) -> None:
        super().__init__()
        self.routes = [list(r) for r in routes]
        self.n_customers = int(n_customers)

    @property
    def size(self) -> int:
        return self.n_customers

    @property
    def n_routes(self) -> int:
        return len(self.routes)

    def prune(self) -> None:
        self.routes = [r for r in self.routes if r]

    def customers(self) -> list[int]:
        return [c for r in self.routes for c in r]

    def locate(self, customer: int) -> tuple[int, int]:
        """Return ``(route_index, position)`` of a customer, or ``(-1, -1)``."""
        for ri, r in enumerate(self.routes):
            for pi, c in enumerate(r):
                if c == customer:
                    return ri, pi
        return -1, -1

    def copy(self) -> "RouteSetSolution":
        s = RouteSetSolution([r[:] for r in self.routes], self.n_customers)
        s._objective, s._dirty, s._absolute = self._objective, self._dirty, self._absolute
        return s

    def copy_from(self, other: "RouteSetSolution") -> None:
        self.routes = [r[:] for r in other.routes]
        self.n_customers = other.n_customers
        self._objective, self._dirty, self._absolute = other._objective, other._dirty, other._absolute

    def __repr__(self) -> str:  # pragma: no cover
        return f"Routes(n={self.n_customers}, k={self.n_routes}, f={self._objective:.4f})"
