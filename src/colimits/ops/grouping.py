"""Low-level heuristics for the grouping (partition) encoding.

Used by bin packing, where the number of groups is itself the objective. That
makes grouping different from every other encoding in the study: the decision
variable is not "which group for item i" so much as "how few groups can absorb
everything", and operators that only shuffle items between existing bins can
never reduce the count.

Two domain hooks are consulted:

``can_place(solution, item, group)``
    Whether adding ``item`` to ``group`` respects capacity. Defaults to always
    true, which turns the encoding into unconstrained clustering.

``group_slack(solution, group)``
    Remaining capacity, used to order groups for best-fit placement.
"""

from __future__ import annotations

import numpy as np

from ..core.domain import Heuristic, HeuristicType
from ..core.rng import Rng
from ..core.solution import GroupingSolution

__all__ = ["grouping_heuristics"]


def _can_place(domain, sol: GroupingSolution, item: int, group: int) -> bool:
    fn = getattr(domain, "can_place", None)
    return True if fn is None else bool(fn(sol, item, group))


def _slack(domain, sol: GroupingSolution, group: int) -> float:
    fn = getattr(domain, "group_slack", None)
    return 0.0 if fn is None else float(fn(sol, group))


def _can_swap(domain, sol: GroupingSolution, i: int, j: int) -> bool:
    """Whether exchanging items ``i`` and ``j`` between their groups is feasible.

    A swap cannot be validated by two independent ``can_place`` calls: each one
    would see the other item already moved and report a load that never actually
    occurs. The exchange has to be costed as a single simultaneous event, which
    is what this does.
    """
    size_fn = getattr(domain, "item_size", None)
    slack_fn = getattr(domain, "group_slack", None)
    if size_fn is None or slack_fn is None:
        return True
    gi, gj = int(sol.assign[i]), int(sol.assign[j])
    if gi == gj:
        return True
    si, sj = float(size_fn(i)), float(size_fn(j))
    return (float(slack_fn(sol, gj)) + sj - si >= -1e-9) and (float(slack_fn(sol, gi)) + si - sj >= -1e-9)


def _k(intensity: float, n: int, lo: int = 1, hi_frac: float = 0.20) -> int:
    hi = max(lo + 1, int(hi_frac * n))
    return int(lo + intensity * (hi - lo))


def _place_best_fit(domain, sol: GroupingSolution, items: list[int], rng: Rng) -> None:
    """Best-fit placement: tightest feasible group, else open a new one.

    Best-fit rather than first-fit because the tie-breaking behaviour matters
    for the group count: filling the tightest bin preserves large contiguous
    slack elsewhere, which is exactly what the next large item needs.

    Loads are tracked incrementally in a local array rather than recomputed per
    candidate group. The naive version costs O(items * groups * n) because each
    feasibility query rescans the assignment vector, which at n = 500 turns a
    single ruin-and-recreate into tens of millions of operations and starves
    every other operator of budget.
    """
    sizes_fn = getattr(domain, "item_size", None)
    capacity = getattr(domain, "capacity", None)

    if sizes_fn is None or capacity is None:
        for item in items:
            best_g, best_slack = -1, float("inf")
            for g in range(sol.n_groups):
                if _can_place(domain, sol, item, g):
                    s = _slack(domain, sol, g)
                    if s < best_slack:
                        best_slack, best_g = s, g
            if best_g < 0:
                sol.assign[item] = sol.n_groups
                sol.n_groups += 1
            else:
                sol.assign[item] = best_g
        domain.charge(len(items) * max(1, sol.n_groups) / max(1, sol.size))
        return

    capacity = float(capacity)
    assigned = sol.assign >= 0
    item_sizes = np.asarray([float(sizes_fn(i)) for i in range(sol.size)], dtype=np.float64)
    loads = np.zeros(max(1, sol.n_groups), dtype=np.float64)
    if assigned.any() and sol.n_groups > 0:
        loads = np.bincount(sol.assign[assigned], weights=item_sizes[assigned], minlength=sol.n_groups).astype(
            np.float64
        )

    loads = list(loads[: sol.n_groups])
    for item in items:
        s = item_sizes[item]
        best_g, best_load = -1, -1.0
        for g, load in enumerate(loads):
            if load + s <= capacity + 1e-9 and load > best_load:
                best_load, best_g = load, g
        if best_g < 0:
            sol.assign[item] = len(loads)
            loads.append(s)
        else:
            sol.assign[item] = best_g
            loads[best_g] += s
    sol.n_groups = len(loads)
    domain.charge(len(items) * max(1, sol.n_groups) / max(1, sol.size))


# ----------------------------------------------------------------------
# mutation
# ----------------------------------------------------------------------


def move_item_mutation(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Move ``k`` random items to random feasible groups (or to fresh groups)."""
    n = sol.size
    if n < 2:
        return 0.0
    k = _k(intensity, n, lo=1, hi_frac=0.12)
    for _ in range(k):
        item = rng.randint(0, n)
        target = rng.randint(0, sol.n_groups + 1)
        if target >= sol.n_groups:
            sol.assign[item] = sol.n_groups
            sol.n_groups += 1
        elif _can_place(domain, sol, item, target):
            sol.assign[item] = target
    sol.compact()
    sol.invalidate()
    return None


def swap_items_mutation(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Exchange ``k`` pairs of items between their groups.

    Capacity-neutral in aggregate, so it can rebalance loads without ever
    needing to open a bin, which single-item moves frequently cannot do when
    every bin is nearly full.
    """
    n = sol.size
    if n < 2:
        return 0.0
    k = _k(intensity, n, lo=1, hi_frac=0.10)
    for _ in range(k):
        i, j = rng.two_distinct(n)
        gi, gj = int(sol.assign[i]), int(sol.assign[j])
        if gi == gj or not _can_swap(domain, sol, i, j):
            continue
        sol.assign[i], sol.assign[j] = gj, gi
    sol.compact()
    sol.invalidate()
    return None


def empty_group_mutation(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Dissolve the emptiest group and best-fit its items elsewhere.

    This is the move that actually reduces the bin count. Targeting the
    emptiest group rather than a random one makes it far more likely that the
    displaced items find homes, so the group count drops instead of rebounding.
    """
    if sol.n_groups < 2:
        return 0.0
    groups = sol.groups()
    sizes = [len(g) for g in groups]
    target = int(np.argmin([s if s > 0 else 10**9 for s in sizes]))
    items = groups[target]
    if not items:
        sol.compact()
        sol.invalidate()
        return None
    for it in items:
        sol.assign[it] = -1
    remaining = [g for g in range(sol.n_groups) if g != target]
    remap = {g: i for i, g in enumerate(remaining)}
    for i in range(sol.size):
        a = int(sol.assign[i])
        if a >= 0:
            sol.assign[i] = remap[a]
    sol.n_groups = len(remaining)
    rng.shuffle(np.asarray(items))
    _place_best_fit(domain, sol, list(items), rng)
    sol.compact()
    sol.invalidate()
    return None


# ----------------------------------------------------------------------
# local search
# ----------------------------------------------------------------------


def best_fit_local_search(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Repeatedly lift single items and best-fit them back."""
    n = sol.size
    if n < 2:
        return 0.0
    base = domain.evaluate(sol)
    sol.set_objective(base)
    domain.charge(1)
    trials = int(5 + depth * 40)
    for _ in range(trials):
        item = rng.randint(0, n)
        before = sol.assign.copy()
        before_groups = sol.n_groups
        sol.assign[item] = -1
        sol.compact()
        _place_best_fit(domain, sol, [item], rng)
        sol.compact()
        cand = domain.evaluate(sol)
        domain.charge(1)
        if cand <= base - 1e-10:
            base = cand
        else:
            sol.assign = before
            sol.n_groups = before_groups
    sol.set_objective(base)
    sol.invalidate()
    return None


def pairwise_exchange_local_search(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Accept only exchanges that do not worsen the objective."""
    n = sol.size
    if n < 2:
        return 0.0
    base = domain.evaluate(sol)
    sol.set_objective(base)
    domain.charge(1)
    for _ in range(int(5 + depth * 40)):
        i, j = rng.two_distinct(n)
        gi, gj = int(sol.assign[i]), int(sol.assign[j])
        if gi == gj:
            continue
        ok = _can_swap(domain, sol, i, j)
        sol.assign[i], sol.assign[j] = gj, gi
        cand = domain.evaluate(sol) if ok else float("inf")
        domain.charge(1)
        if ok and cand <= base - 1e-10:
            base = cand
        else:
            sol.assign[i], sol.assign[j] = gi, gj
    sol.set_objective(base)
    sol.invalidate()
    return None


# ----------------------------------------------------------------------
# ruin and recreate
# ----------------------------------------------------------------------


def ruin_recreate_grouping(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Remove ``k`` random items and best-fit them back in decreasing size order.

    Decreasing size order is the first-fit-decreasing insight applied to the
    repair step: place the awkward items while there is still slack to place
    them in.
    """
    n = sol.size
    if n < 3:
        return 0.0
    k = _k(intensity, n, lo=2, hi_frac=0.30)
    items = rng.sample(n, k).tolist()
    sizes_fn = getattr(domain, "item_size", None)
    if sizes_fn is not None:
        items.sort(key=lambda i: -float(sizes_fn(i)))
    for it in items:
        sol.assign[it] = -1
    sol.compact()
    _place_best_fit(domain, sol, items, rng)
    sol.compact()
    sol.invalidate()
    return None


def vnd_grouping(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Composite descent: best-fit reinsertion then pairwise exchange."""
    best_fit_local_search(domain, sol, rng, depth, intensity)
    pairwise_exchange_local_search(domain, sol, rng, depth, intensity)
    sol.invalidate()
    return None


def group_crossover(domain, sol: GroupingSolution, rng: Rng, depth: float, intensity: float):
    """Inherit whole groups from the partner, then repair.

    Groups are the meaningful unit of inherited structure in a partitioning
    problem; crossing over individual item assignments destroys exactly the
    information worth passing on.
    """
    partner = getattr(domain, "_crossover_partner", None)
    if partner is None or partner.size != sol.size:
        return move_item_mutation(domain, sol, rng, depth, intensity)
    pgroups = partner.groups()
    if not pgroups:
        return move_item_mutation(domain, sol, rng, depth, intensity)
    take = max(1, int(0.5 * len(pgroups)))
    chosen = rng.sample(len(pgroups), take)
    new_assign = np.full(sol.size, -1, dtype=np.int32)
    g = 0
    for ci in chosen:
        members = pgroups[int(ci)]
        if not members:
            continue
        for m in members:
            new_assign[m] = g
        g += 1
    sol.assign = new_assign
    sol.n_groups = g
    loose = [int(i) for i in np.flatnonzero(new_assign < 0)]
    sizes_fn = getattr(domain, "item_size", None)
    if sizes_fn is not None:
        loose.sort(key=lambda i: -float(sizes_fn(i)))
    _place_best_fit(domain, sol, loose, rng)
    sol.compact()
    sol.invalidate()
    return None


def grouping_heuristics(include_crossover: bool = True) -> list[Heuristic]:
    hs = [
        Heuristic("grp.move", HeuristicType.MUTATION, move_item_mutation, uses_intensity=True),
        Heuristic("grp.swap", HeuristicType.MUTATION, swap_items_mutation, uses_intensity=True),
        Heuristic("grp.empty", HeuristicType.MUTATION, empty_group_mutation),
        Heuristic("grp.ruin", HeuristicType.RUIN_RECREATE, ruin_recreate_grouping, uses_intensity=True),
        Heuristic("grp.ls.bestfit", HeuristicType.LOCAL_SEARCH, best_fit_local_search, uses_depth=True),
        Heuristic("grp.ls.exchange", HeuristicType.LOCAL_SEARCH, pairwise_exchange_local_search, uses_depth=True),
        Heuristic("grp.ls.vnd", HeuristicType.LOCAL_SEARCH, vnd_grouping, uses_depth=True),
    ]
    if include_crossover:
        hs.append(Heuristic("grp.x.groups", HeuristicType.CROSSOVER, group_crossover))
    return hs
