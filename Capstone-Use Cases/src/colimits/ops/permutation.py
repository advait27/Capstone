"""Low-level heuristics for the permutation encoding.

Shared unchanged by TSP, PFSP, JSSP and QAP. Every function has the signature
required by :class:`~colimits.core.domain.Heuristic`::

    fn(domain, solution, rng, depth, intensity) -> float | None

Returning a float means "this is the exact objective delta I caused"; returning
``None`` means "re-evaluate me from scratch".

``intensity`` scales how destructive the mutation operators are and ``depth``
scales how long the local searches keep going. Both live in ``[0, 1]`` and are
set by the solver above the barrier, which is how a problem-independent
algorithm exercises problem-independent control over search behaviour.
"""

from __future__ import annotations

import numpy as np

from ..core.domain import Heuristic, HeuristicType, ProblemDomain
from ..core.rng import Rng
from ..core.solution import PermutationSolution
from .deltas import DELTA_OR_OPT, DELTA_SWAP, DELTA_TWO_OPT, delta_hook

__all__ = ["permutation_heuristics", "SWEEP_LIMIT"]

SWEEP_LIMIT = 250
"""Above this size, exhaustive O(n^2) neighbourhood sweeps switch to sampling.

Chosen so that one sweep stays in the low milliseconds. The threshold is a real
methodological choice, not an implementation detail: it is the point beyond
which the local searches stop being exact descents and become stochastic ones,
and any conclusion drawn about behaviour either side of it has to say so.
"""


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------


def _scaled(intensity: float, n: int, lo: int = 1, hi_frac: float = 0.25) -> int:
    """Map an intensity in [0,1] onto a move size in [lo, hi_frac * n]."""
    hi = max(lo + 1, int(hi_frac * n))
    return int(lo + intensity * (hi - lo))


def _passes(depth: float, base: int = 1, top: int = 8) -> int:
    return int(base + depth * (top - base))


def _reverse(perm: np.ndarray, i: int, j: int) -> None:
    """Reverse the inclusive slice ``[i, j]`` in place."""
    perm[i : j + 1] = perm[i : j + 1][::-1]


# ----------------------------------------------------------------------
# mutation
# ----------------------------------------------------------------------


def swap_mutation(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Swap ``k`` random pairs of positions; ``k`` grows with intensity."""
    n = sol.size
    if n < 2:
        return 0.0
    k = _scaled(intensity, n, lo=1, hi_frac=0.10)
    dfn = delta_hook(domain, DELTA_SWAP)
    total = 0.0
    for _ in range(k):
        i, j = rng.two_distinct(n)
        if dfn is not None:
            total += dfn(sol, i, j)
        sol.perm[i], sol.perm[j] = sol.perm[j], sol.perm[i]
    if dfn is None:
        sol.invalidate()
        return None
    domain.charge(k / max(1, n))
    return total


def insertion_mutation(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Lift ``k`` elements out and reinsert them at random positions."""
    n = sol.size
    if n < 3:
        return 0.0
    k = _scaled(intensity, n, lo=1, hi_frac=0.10)
    perm = sol.perm
    for _ in range(k):
        i, j = rng.two_distinct(n)
        val = perm[i]
        if i < j:
            perm[i:j] = perm[i + 1 : j + 1]
        else:
            perm[j + 1 : i + 1] = perm[j:i]
        perm[j] = val
    sol.invalidate()
    return None


def reversal_mutation(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Reverse a contiguous segment whose length scales with intensity."""
    n = sol.size
    if n < 3:
        return 0.0
    length = max(2, _scaled(intensity, n, lo=2, hi_frac=0.30))
    i = rng.randint(0, max(1, n - length))
    j = min(n - 1, i + length - 1)
    dfn = delta_hook(domain, DELTA_TWO_OPT)
    if dfn is not None:
        d = dfn(sol, i, j)
        _reverse(sol.perm, i, j)
        domain.charge(1.0 / max(1, n))
        return d
    _reverse(sol.perm, i, j)
    sol.invalidate()
    return None


def scramble_mutation(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Shuffle a contiguous segment. The most destructive mutation available."""
    n = sol.size
    if n < 3:
        return 0.0
    length = max(2, _scaled(intensity, n, lo=3, hi_frac=0.35))
    i = rng.randint(0, max(1, n - length))
    j = min(n, i + length)
    seg = sol.perm[i:j].copy()
    rng.shuffle(seg)
    sol.perm[i:j] = seg
    sol.invalidate()
    return None


def block_move_mutation(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Relocate a whole block to another position (an Or-opt style jump)."""
    n = sol.size
    if n < 4:
        return 0.0
    length = max(1, _scaled(intensity, n, lo=1, hi_frac=0.15))
    length = min(length, n - 2)
    i = rng.randint(0, n - length)
    block = sol.perm[i : i + length].copy()
    rest = np.delete(sol.perm, np.arange(i, i + length))
    pos = rng.randint(0, rest.size + 1)
    sol.perm = np.concatenate([rest[:pos], block, rest[pos:]]).astype(np.int32)
    sol.invalidate()
    return None


# ----------------------------------------------------------------------
# local search
# ----------------------------------------------------------------------


def two_opt_local_search(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """First-improvement 2-opt.

    Uses the domain's constant-time delta when one exists (TSP), otherwise falls
    back to full re-evaluation and caps the neighbourhood sample so the cost
    stays bounded on problems where a move costs O(n*m) to price.
    """
    n = sol.size
    if n < 4:
        return 0.0
    dfn = delta_hook(domain, DELTA_TWO_OPT)
    passes = _passes(depth, 1, 6)

    if dfn is not None:
        total = 0.0
        checked = 0
        if n <= SWEEP_LIMIT:
            for _ in range(passes):
                improved = False
                for i in range(1, n - 1):
                    for j in range(i + 1, n):
                        checked += 1
                        d = dfn(sol, i, j)
                        if d < -1e-10:
                            _reverse(sol.perm, i, j)
                            total += d
                            improved = True
                if not improved:
                    break
        else:
            # An exhaustive sweep is O(n^2) per pass. Beyond a few hundred
            # elements a single call would eat the whole time budget, so the
            # neighbourhood is sampled at a rate the solver controls through
            # `depth`. The operator stays useful at every scale instead of
            # becoming an accidental denial of service on the large instances.
            trials = int(n * (2 + depth * 8))
            for _ in range(trials):
                i, j = sorted(rng.two_distinct(n))
                if i == 0 and j == n - 1:
                    continue
                checked += 1
                d = dfn(sol, i, j)
                if d < -1e-10:
                    _reverse(sol.perm, i, j)
                    total += d
        domain.charge(max(1.0, checked / max(1, n)))
        return total

    # No delta available: sample the neighbourhood and price moves in full.
    budget = int(8 + depth * 40)
    base = domain.evaluate(sol)
    sol.set_objective(base)
    domain.charge(1)
    total = 0.0
    for _ in range(budget):
        i, j = sorted(rng.two_distinct(n))
        if j - i < 1:
            continue
        _reverse(sol.perm, i, j)
        cand = domain.evaluate(sol)
        domain.charge(1)
        if cand < base - 1e-10:
            total += cand - base
            base = cand
        else:
            _reverse(sol.perm, i, j)
    sol.set_objective(base)
    return total


def or_opt_local_search(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """First-improvement Or-opt: relocate segments of length 1 to 3."""
    n = sol.size
    if n < 5:
        return 0.0
    dfn = delta_hook(domain, DELTA_OR_OPT)
    passes = _passes(depth, 1, 4)

    if dfn is not None:
        total = 0.0
        checked = 0
        if n <= SWEEP_LIMIT:
            for _ in range(passes):
                improved = False
                for seg in (1, 2, 3):
                    for i in range(n - seg):
                        for j in range(n - seg):
                            if abs(j - i) <= seg:
                                continue
                            checked += 1
                            d = dfn(sol, i, j, seg)
                            if d < -1e-10:
                                _apply_or_opt(sol.perm, i, j, seg)
                                total += d
                                improved = True
                                break
                if not improved:
                    break
        else:
            trials = int(n * (1 + depth * 5))
            for _ in range(trials):
                seg = 1 + rng.randint(0, 3)
                if n - seg < 2:
                    break
                i = rng.randint(0, n - seg)
                j = rng.randint(0, n - seg)
                if abs(j - i) <= seg:
                    continue
                checked += 1
                d = dfn(sol, i, j, seg)
                if d < -1e-10:
                    _apply_or_opt(sol.perm, i, j, seg)
                    total += d
        domain.charge(max(1.0, checked / max(1, n)))
        return total

    budget = int(8 + depth * 40)
    base = domain.evaluate(sol)
    sol.set_objective(base)
    domain.charge(1)
    total = 0.0
    for _ in range(budget):
        seg = 1 + rng.randint(0, 3)
        if n - seg < 2:
            break
        i = rng.randint(0, n - seg)
        j = rng.randint(0, n - seg)
        if abs(j - i) <= seg:
            continue
        before = sol.perm.copy()
        _apply_or_opt(sol.perm, i, j, seg)
        cand = domain.evaluate(sol)
        domain.charge(1)
        if cand < base - 1e-10:
            total += cand - base
            base = cand
        else:
            sol.perm = before
    sol.set_objective(base)
    return total


def _apply_or_opt(perm: np.ndarray, i: int, j: int, seg: int) -> None:
    """Move the block starting at ``i`` of length ``seg`` to position ``j``."""
    block = perm[i : i + seg].copy()
    rest = np.delete(perm, np.arange(i, i + seg))
    pos = j if j < i else j - seg
    pos = max(0, min(pos, rest.size))
    perm[:] = np.concatenate([rest[:pos], block, rest[pos:]])


def swap_local_search(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Best-improvement over a sampled swap neighbourhood.

    QAP is the motivating case: its swap delta is exact and O(n), so a full
    O(n^2) sweep costs O(n^3) and becomes the dominant expense on large
    instances. Sampling keeps the operator usable at every scale the study
    reaches, and the sample size is under the solver's control via ``depth``.
    """
    n = sol.size
    if n < 2:
        return 0.0
    dfn = delta_hook(domain, DELTA_SWAP)
    sample = int(n * (1 + depth * 4))
    total = 0.0

    if dfn is not None:
        for _ in range(_passes(depth, 1, 3)):
            best_d, best_ij = -1e-10, None
            for _ in range(sample):
                i, j = rng.two_distinct(n)
                d = dfn(sol, i, j)
                if d < best_d:
                    best_d, best_ij = d, (i, j)
            if best_ij is None:
                break
            i, j = best_ij
            sol.perm[i], sol.perm[j] = sol.perm[j], sol.perm[i]
            total += best_d
        domain.charge(max(1.0, sample / max(1, n)))
        return total

    base = domain.evaluate(sol)
    sol.set_objective(base)
    domain.charge(1)
    for _ in range(int(6 + depth * 30)):
        i, j = rng.two_distinct(n)
        sol.perm[i], sol.perm[j] = sol.perm[j], sol.perm[i]
        cand = domain.evaluate(sol)
        domain.charge(1)
        if cand < base - 1e-10:
            total += cand - base
            base = cand
        else:
            sol.perm[i], sol.perm[j] = sol.perm[j], sol.perm[i]
    sol.set_objective(base)
    return total


def vnd_local_search(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Variable neighbourhood descent: swap, then Or-opt, then 2-opt.

    Cycling back to the first neighbourhood after any improvement is what
    distinguishes VND from simply running the three operators in sequence, and
    it is consistently the strongest single local search in the portfolio.
    """
    total = 0.0
    for _ in range(_passes(depth, 1, 3)):
        d1 = swap_local_search(domain, sol, rng, depth, intensity) or 0.0
        d2 = or_opt_local_search(domain, sol, rng, depth, intensity) or 0.0
        d3 = two_opt_local_search(domain, sol, rng, depth, intensity) or 0.0
        step = d1 + d2 + d3
        total += step
        if step > -1e-9:
            break
    if sol.dirty:
        return None
    return total


# ----------------------------------------------------------------------
# ruin and recreate
# ----------------------------------------------------------------------


def random_ruin_recreate(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Remove random elements, then greedily reinsert them one at a time.

    Greedy reinsertion prices every candidate position when the domain exposes
    an insertion cost, and otherwise samples positions and prices them by full
    evaluation. This is the operator that lets the search escape the basins that
    2-opt and Or-opt cannot leave.
    """
    n = sol.size
    if n < 4:
        return 0.0
    k = max(1, _scaled(intensity, n, lo=1, hi_frac=0.30))
    removed_idx = rng.sample(n, k)
    removed = sol.perm[removed_idx].copy()
    remaining = np.delete(sol.perm, removed_idx)
    _greedy_reinsert(domain, sol, remaining, removed, rng)
    sol.invalidate()
    return None


def segment_ruin_recreate(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Remove a contiguous block and reinsert its members greedily.

    Contiguous removal is more disruptive than scattered removal on problems
    with strong locality (routing, scheduling) because it deletes an entire
    chunk of learned structure rather than poking holes in it.
    """
    n = sol.size
    if n < 6:
        return 0.0
    length = max(2, _scaled(intensity, n, lo=2, hi_frac=0.25))
    length = min(length, n - 2)
    i = rng.randint(0, n - length)
    removed = sol.perm[i : i + length].copy()
    rng.shuffle(removed)
    remaining = np.delete(sol.perm, np.arange(i, i + length))
    _greedy_reinsert(domain, sol, remaining, removed, rng)
    sol.invalidate()
    return None


def _greedy_reinsert(
    domain: ProblemDomain,
    sol: PermutationSolution,
    remaining: np.ndarray,
    removed: np.ndarray,
    rng: Rng,
) -> None:
    cost_fn = getattr(domain, "insertion_cost", None)

    if cost_fn is not None:
        # Sequential greedy insertion, priced on the partial sequence. Only
        # valid where the domain declares an insertion cost, which it does
        # exactly when a partial sequence has a well-defined cost (routing).
        cur = list(remaining)
        for item in removed:
            best_pos, best_c = 0, float("inf")
            for pos in range(len(cur) + 1):
                c = cost_fn(cur, int(item), pos)
                if c < best_c:
                    best_c, best_pos = c, pos
            domain.charge(len(cur) / max(1, sol.size))
            cur.insert(best_pos, int(item))
        sol.perm = np.asarray(cur, dtype=np.int32)
        return

    # Otherwise the objective is only defined on complete solutions: the QAP
    # cost of a partial assignment is not a well-formed quantity, and evaluating
    # one would be meaningless rather than merely slow. So the removed elements
    # are first put back at random to restore completeness, and each is then
    # relocated by evaluating whole candidate solutions.
    cur = list(remaining)
    for item in removed:
        cur.insert(rng.randint(0, len(cur) + 1), int(item))
    sol.perm = np.asarray(cur, dtype=np.int32)

    base = domain.evaluate(sol)
    domain.charge(1)
    probes = min(12, max(2, sol.size // 4))
    for item in removed:
        pos_now = int(np.flatnonzero(sol.perm == int(item))[0])
        block = sol.perm[pos_now : pos_now + 1].copy()
        rest = np.delete(sol.perm, pos_now)
        candidates = rng.sample(rest.size + 1, probes)
        best_perm, best_c = sol.perm.copy(), base
        for pos in candidates:
            trial = np.concatenate([rest[: int(pos)], block, rest[int(pos) :]]).astype(np.int32)
            sol.perm = trial
            c = domain.evaluate(sol)
            domain.charge(1)
            if c < best_c:
                best_c, best_perm = c, trial.copy()
        sol.perm = best_perm
        base = best_c
    sol.set_objective(base)


# ----------------------------------------------------------------------
# crossover
# ----------------------------------------------------------------------


def order_crossover(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """Order crossover (OX), generalised to multisets.

    The multiset generalisation matters: the job-shop encoding repeats each job
    once per machine, so the textbook OX (which assumes distinct elements) would
    silently corrupt the schedule. Tracking remaining multiplicities instead of
    membership keeps the operator correct for both cases.
    """
    partner = getattr(domain, "_crossover_partner", None)
    if partner is None:
        return swap_mutation(domain, sol, rng, depth, intensity)
    n = sol.size
    if n < 3 or partner.size != n:
        return None

    a, b = sorted(rng.two_distinct(n))
    child = np.full(n, -1, dtype=np.int32)
    child[a : b + 1] = sol.perm[a : b + 1]

    need: dict[int, int] = {}
    for v in sol.perm:
        need[int(v)] = need.get(int(v), 0) + 1
    for v in child[a : b + 1]:
        need[int(v)] -= 1

    write = (b + 1) % n
    for step in range(n):
        v = int(partner.perm[(b + 1 + step) % n])
        if need.get(v, 0) > 0:
            while child[write] != -1:
                write = (write + 1) % n
            child[write] = v
            need[v] -= 1
    leftovers = [k for k, c in need.items() for _ in range(max(0, c))]
    for v in leftovers:
        idx = int(np.argmax(child == -1))
        if child[idx] == -1:
            child[idx] = v

    sol.perm = child
    sol.invalidate()
    return None


def partially_mapped_crossover(domain, sol: PermutationSolution, rng: Rng, depth: float, intensity: float):
    """PMX. Falls back to OX when the encoding is a multiset rather than a permutation."""
    partner = getattr(domain, "_crossover_partner", None)
    if partner is None:
        return swap_mutation(domain, sol, rng, depth, intensity)
    n = sol.size
    if n < 3 or partner.size != n:
        return None
    if np.unique(sol.perm).size != n:
        return order_crossover(domain, sol, rng, depth, intensity)

    a, b = sorted(rng.two_distinct(n))
    child = np.full(n, -1, dtype=np.int32)
    child[a : b + 1] = sol.perm[a : b + 1]
    inside = set(int(v) for v in child[a : b + 1])

    for pos in range(a, b + 1):
        v = int(partner.perm[pos])
        if v in inside:
            continue
        cursor = pos
        while True:
            mapped = int(sol.perm[cursor])
            cursor = int(np.where(partner.perm == mapped)[0][0])
            if child[cursor] == -1:
                child[cursor] = v
                break
    for pos in range(n):
        if child[pos] == -1:
            child[pos] = partner.perm[pos]

    sol.perm = child
    sol.invalidate()
    return None


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------


def permutation_heuristics(include_crossover: bool = True) -> list[Heuristic]:
    """The standard permutation portfolio exposed across the domain barrier."""
    hs = [
        Heuristic("perm.swap", HeuristicType.MUTATION, swap_mutation, uses_intensity=True),
        Heuristic("perm.insert", HeuristicType.MUTATION, insertion_mutation, uses_intensity=True),
        Heuristic("perm.reverse", HeuristicType.MUTATION, reversal_mutation, uses_intensity=True),
        Heuristic("perm.scramble", HeuristicType.MUTATION, scramble_mutation, uses_intensity=True),
        Heuristic("perm.blockmove", HeuristicType.MUTATION, block_move_mutation, uses_intensity=True),
        Heuristic("perm.ruin.random", HeuristicType.RUIN_RECREATE, random_ruin_recreate, uses_intensity=True),
        Heuristic("perm.ruin.segment", HeuristicType.RUIN_RECREATE, segment_ruin_recreate, uses_intensity=True),
        Heuristic("perm.ls.2opt", HeuristicType.LOCAL_SEARCH, two_opt_local_search, uses_depth=True),
        Heuristic("perm.ls.oropt", HeuristicType.LOCAL_SEARCH, or_opt_local_search, uses_depth=True),
        Heuristic("perm.ls.swap", HeuristicType.LOCAL_SEARCH, swap_local_search, uses_depth=True),
        Heuristic("perm.ls.vnd", HeuristicType.LOCAL_SEARCH, vnd_local_search, uses_depth=True),
    ]
    if include_crossover:
        hs += [
            Heuristic("perm.x.ox", HeuristicType.CROSSOVER, order_crossover),
            Heuristic("perm.x.pmx", HeuristicType.CROSSOVER, partially_mapped_crossover),
        ]
    return hs
