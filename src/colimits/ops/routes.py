"""Low-level heuristics for the route-set encoding (CVRP, VRPTW).

Routing is the one encoding in the study where the objective is cleanly
*separable*: total cost is the sum of independent per-route costs. Every
operator here exploits that. Moving a customer from route A to route B changes
only two terms of the sum, so the exact objective delta costs two route
evaluations rather than a full O(n) sweep, and a local search can afford to
examine thousands of candidate moves inside the same budget that would buy a few
dozen full evaluations.

Domain hooks:

``route_cost(route) -> float``
    Cost of one route including any penalised constraint violation (capacity
    overflow, time-window lateness). Folding penalties into the route cost is
    what keeps the objective separable even for the constrained variants.

``relatedness(a, b) -> float``
    Similarity of two customers, used by Shaw removal. Defaults to no guidance.

``fleet_penalty(n_routes) -> float``
    Global term for using a given number of vehicles. Operators that change the
    route count decline to compute a delta and request full re-evaluation.
"""

from __future__ import annotations

import numpy as np

from ..core.domain import Heuristic, HeuristicType
from ..core.rng import Rng
from ..core.solution import RouteSetSolution

__all__ = ["route_heuristics"]


def _cost(domain, route: list[int]) -> float:
    return float(domain.route_cost(route))


def _k(intensity: float, n: int, lo: int = 1, hi_frac: float = 0.25) -> int:
    hi = max(lo + 1, int(hi_frac * n))
    return int(lo + intensity * (hi - lo))


def _nonempty_route_indices(sol: RouteSetSolution) -> list[int]:
    return [i for i, r in enumerate(sol.routes) if r]


# ----------------------------------------------------------------------
# mutation
# ----------------------------------------------------------------------


def relocate_mutation(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Move ``k`` random customers to random positions in random routes."""
    idx = _nonempty_route_indices(sol)
    if not idx:
        return 0.0
    k = _k(intensity, sol.n_customers, lo=1, hi_frac=0.10)
    delta = 0.0
    for _ in range(k):
        idx = _nonempty_route_indices(sol)
        if not idx:
            break
        ri = int(rng.choice(idx))
        src = sol.routes[ri]
        pi = rng.randint(0, len(src))
        cust = src[pi]
        rj = rng.randint(0, len(sol.routes))
        dst = sol.routes[rj]
        before = _cost(domain, src) + (_cost(domain, dst) if rj != ri else 0.0)
        src.pop(pi)
        pos = rng.randint(0, len(dst) + 1)
        dst.insert(pos, cust)
        after = _cost(domain, src) + (_cost(domain, dst) if rj != ri else 0.0)
        if rj == ri:
            after = _cost(domain, src)
            before = before
        delta += after - before
        domain.charge(2.0 / max(1, sol.n_customers))
    if any(not r for r in sol.routes):
        sol.prune()
        sol.invalidate()
        return None
    return delta


def swap_customers_mutation(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Exchange ``k`` pairs of customers between routes."""
    idx = _nonempty_route_indices(sol)
    if len(idx) < 1:
        return 0.0
    k = _k(intensity, sol.n_customers, lo=1, hi_frac=0.10)
    delta = 0.0
    for _ in range(k):
        idx = _nonempty_route_indices(sol)
        if len(idx) < 2:
            break
        a, b = rng.two_distinct(len(idx))
        ra, rb = sol.routes[idx[a]], sol.routes[idx[b]]
        pa, pb = rng.randint(0, len(ra)), rng.randint(0, len(rb))
        before = _cost(domain, ra) + _cost(domain, rb)
        ra[pa], rb[pb] = rb[pb], ra[pa]
        delta += _cost(domain, ra) + _cost(domain, rb) - before
        domain.charge(4.0 / max(1, sol.n_customers))
    return delta


def segment_reversal_mutation(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Reverse a segment inside one route (an intra-route 2-opt step)."""
    idx = [i for i, r in enumerate(sol.routes) if len(r) >= 3]
    if not idx:
        return 0.0
    ri = int(rng.choice(idx))
    r = sol.routes[ri]
    i, j = sorted(rng.two_distinct(len(r)))
    before = _cost(domain, r)
    r[i : j + 1] = r[i : j + 1][::-1]
    domain.charge(2.0 / max(1, sol.n_customers))
    return _cost(domain, r) - before


def split_route_mutation(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Cut one route into two.

    Changes the route count, so it requests full re-evaluation rather than
    reporting a delta. Splitting is the only way to relieve a route that is
    over capacity when every other route is also full.
    """
    idx = [i for i, r in enumerate(sol.routes) if len(r) >= 2]
    if not idx:
        return 0.0
    ri = int(rng.choice(idx))
    r = sol.routes[ri]
    cut = rng.randint(1, len(r))
    sol.routes[ri] = r[:cut]
    sol.routes.append(r[cut:])
    sol.prune()
    sol.invalidate()
    return None


def merge_routes_mutation(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Concatenate two routes into one."""
    idx = _nonempty_route_indices(sol)
    if len(idx) < 2:
        return 0.0
    a, b = rng.two_distinct(len(idx))
    ia, ib = idx[a], idx[b]
    sol.routes[ia] = sol.routes[ia] + sol.routes[ib]
    sol.routes[ib] = []
    sol.prune()
    sol.invalidate()
    return None


# ----------------------------------------------------------------------
# local search
# ----------------------------------------------------------------------


def intra_route_two_opt(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Exhaustive first-improvement 2-opt inside every route.

    Routes are short relative to the whole instance, so the full O(len^2) sweep
    per route is affordable and gives a genuine local optimum rather than the
    sampled approximation the inter-route operators must settle for.
    """
    total = 0.0
    passes = int(1 + depth * 4)
    for _ in range(passes):
        improved = False
        for r in sol.routes:
            if len(r) < 4:
                continue
            base = _cost(domain, r)
            for i in range(len(r) - 1):
                for j in range(i + 2, len(r)):
                    r[i : j + 1] = r[i : j + 1][::-1]
                    c = _cost(domain, r)
                    if c < base - 1e-10:
                        total += c - base
                        base = c
                        improved = True
                    else:
                        r[i : j + 1] = r[i : j + 1][::-1]
            domain.charge(len(r) / max(1, sol.n_customers))
        if not improved:
            break
    return total


def inter_route_relocate(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Best-improvement relocation of single customers across routes."""
    total = 0.0
    trials = int(sol.n_customers * (1 + depth * 3))
    for _ in range(trials):
        idx = _nonempty_route_indices(sol)
        if not idx:
            break
        ri = int(rng.choice(idx))
        src = sol.routes[ri]
        pi = rng.randint(0, len(src))
        cust = src[pi]
        base_src = _cost(domain, src)
        src.pop(pi)
        new_src = _cost(domain, src)

        best_gain, best = 0.0, None
        for rj, dst in enumerate(sol.routes):
            if rj == ri:
                continue
            base_dst = _cost(domain, dst)
            for pos in range(len(dst) + 1):
                dst.insert(pos, cust)
                gain = (new_src + _cost(domain, dst)) - (base_src + base_dst)
                dst.pop(pos)
                if gain < best_gain - 1e-10:
                    best_gain, best = gain, (rj, pos)
        domain.charge(len(sol.routes) * 2.0 / max(1, sol.n_customers))
        if best is None:
            src.insert(pi, cust)
        else:
            rj, pos = best
            sol.routes[rj].insert(pos, cust)
            total += best_gain
    if any(not r for r in sol.routes):
        sol.prune()
        sol.invalidate()
        return None
    return total


def inter_route_swap(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """First-improvement exchange of customer pairs between routes."""
    total = 0.0
    trials = int(sol.n_customers * (1 + depth * 3))
    for _ in range(trials):
        idx = _nonempty_route_indices(sol)
        if len(idx) < 2:
            break
        a, b = rng.two_distinct(len(idx))
        ra, rb = sol.routes[idx[a]], sol.routes[idx[b]]
        pa, pb = rng.randint(0, len(ra)), rng.randint(0, len(rb))
        before = _cost(domain, ra) + _cost(domain, rb)
        ra[pa], rb[pb] = rb[pb], ra[pa]
        after = _cost(domain, ra) + _cost(domain, rb)
        domain.charge(4.0 / max(1, sol.n_customers))
        if after < before - 1e-10:
            total += after - before
        else:
            ra[pa], rb[pb] = rb[pb], ra[pa]
    return total


def or_opt_routes(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Relocate short chains of 2 to 3 consecutive customers between routes.

    Single-customer relocation cannot move a tightly coupled pair without first
    passing through a worse intermediate solution. Chain relocation crosses that
    barrier in one move, which is why it earns its place alongside the plain
    relocate operator.
    """
    total = 0.0
    trials = int(sol.n_customers * (0.5 + depth * 2))
    for _ in range(trials):
        idx = [i for i, r in enumerate(sol.routes) if len(r) >= 2]
        if not idx:
            break
        ri = int(rng.choice(idx))
        src = sol.routes[ri]
        seg = min(len(src), 2 + rng.randint(0, 2))
        start = rng.randint(0, len(src) - seg + 1)
        chain = src[start : start + seg]
        base_src = _cost(domain, src)
        del src[start : start + seg]
        new_src = _cost(domain, src)

        best_gain, best = 0.0, None
        for rj, dst in enumerate(sol.routes):
            if rj == ri:
                continue
            base_dst = _cost(domain, dst)
            for pos in range(len(dst) + 1):
                dst[pos:pos] = chain
                gain = (new_src + _cost(domain, dst)) - (base_src + base_dst)
                del dst[pos : pos + seg]
                if gain < best_gain - 1e-10:
                    best_gain, best = gain, (rj, pos)
        domain.charge(len(sol.routes) * 2.0 / max(1, sol.n_customers))
        if best is None:
            src[start:start] = chain
        else:
            rj, pos = best
            sol.routes[rj][pos:pos] = chain
            total += best_gain
    if any(not r for r in sol.routes):
        sol.prune()
        sol.invalidate()
        return None
    return total


# ----------------------------------------------------------------------
# ruin and recreate
# ----------------------------------------------------------------------


def _extract(sol: RouteSetSolution, customers: set[int]) -> None:
    for r in sol.routes:
        r[:] = [c for c in r if c not in customers]
    sol.prune()


def _greedy_insert(domain, sol: RouteSetSolution, pool: list[int], rng: Rng, regret: int = 1) -> None:
    """Insert customers one at a time, optionally using regret-k ordering.

    Regret-2 insertion asks not "which insertion is cheapest" but "which
    customer will suffer most if I delay it", which is the standard fix for
    greedy insertion's habit of leaving the awkward customers until no good
    position remains.
    """
    pool = list(pool)
    while pool:
        best_choice = None
        best_key = float("inf")
        for cust in pool:
            costs: list[tuple[float, int, int]] = []
            for rj, dst in enumerate(sol.routes):
                base = _cost(domain, dst)
                for pos in range(len(dst) + 1):
                    dst.insert(pos, cust)
                    c = _cost(domain, dst) - base
                    dst.pop(pos)
                    costs.append((c, rj, pos))
            new_route_cost = _cost(domain, [cust])
            costs.append((new_route_cost, -1, 0))
            costs.sort(key=lambda t: t[0])
            if regret <= 1:
                key = costs[0][0]
            else:
                k = min(regret, len(costs))
                key = -sum(costs[i][0] - costs[0][0] for i in range(1, k))
            if key < best_key:
                best_key = key
                best_choice = (cust, costs[0][1], costs[0][2])
        cust, rj, pos = best_choice
        if rj < 0:
            sol.routes.append([cust])
        else:
            sol.routes[rj].insert(pos, cust)
        pool.remove(cust)
        domain.charge(len(sol.routes) * 2.0 / max(1, sol.n_customers))


def random_removal_recreate(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Remove random customers, reinsert greedily."""
    custs = sol.customers()
    if len(custs) < 2:
        return 0.0
    k = min(len(custs), _k(intensity, sol.n_customers, lo=2, hi_frac=0.30))
    chosen = [custs[int(i)] for i in rng.sample(len(custs), k)]
    _extract(sol, set(chosen))
    _greedy_insert(domain, sol, chosen, rng, regret=1)
    sol.invalidate()
    return None


def shaw_removal_recreate(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Shaw (related) removal followed by regret-2 reinsertion.

    Removing mutually similar customers means the repair step has real freedom
    to rearrange them, whereas removing unrelated customers usually just puts
    each one back where it came from.
    """
    custs = sol.customers()
    if len(custs) < 3:
        return random_removal_recreate(domain, sol, rng, depth, intensity)
    rel = getattr(domain, "relatedness", None)
    if rel is None:
        return random_removal_recreate(domain, sol, rng, depth, intensity)

    k = min(len(custs), _k(intensity, sol.n_customers, lo=2, hi_frac=0.30))
    seed = custs[rng.randint(0, len(custs))]
    chosen = [seed]
    while len(chosen) < k:
        ref = chosen[rng.randint(0, len(chosen))]
        pool = [c for c in custs if c not in chosen]
        if not pool:
            break
        pool.sort(key=lambda c: rel(ref, c))
        y = rng.random() ** 4
        chosen.append(pool[int(y * len(pool))])
    _extract(sol, set(chosen))
    _greedy_insert(domain, sol, chosen, rng, regret=2)
    sol.invalidate()
    return None


def worst_removal_recreate(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Remove the customers whose presence costs the most, then reinsert."""
    custs = sol.customers()
    if len(custs) < 3:
        return random_removal_recreate(domain, sol, rng, depth, intensity)
    scores: list[tuple[float, int]] = []
    for ri, r in enumerate(sol.routes):
        base = _cost(domain, r)
        for pi, c in enumerate(r):
            trimmed = r[:pi] + r[pi + 1 :]
            scores.append((base - _cost(domain, trimmed), c))
    domain.charge(len(custs) / max(1, sol.n_customers))
    scores.sort(key=lambda t: -t[0])
    k = min(len(scores), _k(intensity, sol.n_customers, lo=2, hi_frac=0.25))
    chosen: list[int] = []
    pool = [c for _, c in scores]
    while pool and len(chosen) < k:
        y = rng.random() ** 3
        chosen.append(pool.pop(int(y * len(pool))))
    _extract(sol, set(chosen))
    _greedy_insert(domain, sol, chosen, rng, regret=2)
    sol.invalidate()
    return None


def route_elimination(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Dissolve the smallest route and reinsert its customers elsewhere.

    Reducing vehicle count is usually the highest-value single improvement in a
    fleet-limited instance, and no sequence of relocations will find it on its
    own because every intermediate step looks worse.
    """
    idx = _nonempty_route_indices(sol)
    if len(idx) < 2:
        return 0.0
    target = min(idx, key=lambda i: len(sol.routes[i]))
    chosen = list(sol.routes[target])
    sol.routes[target] = []
    sol.prune()
    _greedy_insert(domain, sol, chosen, rng, regret=2)
    sol.invalidate()
    return None


def vnd_routes(domain, sol: RouteSetSolution, rng: Rng, depth: float, intensity: float):
    """Variable neighbourhood descent over the four routing neighbourhoods.

    Intra-route 2-opt, then inter-route relocation, then exchange, then chain
    relocation, cycling back to the first whenever anything improves.

    This composite exists for a reason of experimental fairness. Iterated local
    search and iterated greedy apply *every* local search in sequence each
    iteration, so they get the benefit of neighbourhood composition for free,
    hardcoded by their designer. A hyper-heuristic choosing one operator at a
    time can only match that by learning a sequence, which it cannot do in the
    few dozen iterations an expensive routing instance affords. Exposing the
    composite as a single heuristic puts the same capability behind the barrier,
    available to every solver on equal terms, so the comparison measures
    adaptive control rather than who was handed a better fixed recipe.
    """
    total = 0.0
    for _ in range(int(1 + depth * 3)):
        step = 0.0
        for fn in (intra_route_two_opt, inter_route_relocate, inter_route_swap, or_opt_routes):
            value = fn(domain, sol, rng, depth, intensity)
            if value is None:
                sol.invalidate()
                return None
            step += value
        total += step
        if step > -1e-9:
            break
    return None if sol.dirty else total


def route_heuristics() -> list[Heuristic]:
    return [
        Heuristic("rt.relocate", HeuristicType.MUTATION, relocate_mutation, uses_intensity=True),
        Heuristic("rt.swap", HeuristicType.MUTATION, swap_customers_mutation, uses_intensity=True),
        Heuristic("rt.reverse", HeuristicType.MUTATION, segment_reversal_mutation),
        Heuristic("rt.split", HeuristicType.MUTATION, split_route_mutation),
        Heuristic("rt.merge", HeuristicType.MUTATION, merge_routes_mutation),
        Heuristic("rt.ruin.random", HeuristicType.RUIN_RECREATE, random_removal_recreate, uses_intensity=True),
        Heuristic("rt.ruin.shaw", HeuristicType.RUIN_RECREATE, shaw_removal_recreate, uses_intensity=True),
        Heuristic("rt.ruin.worst", HeuristicType.RUIN_RECREATE, worst_removal_recreate, uses_intensity=True),
        Heuristic("rt.ruin.elim", HeuristicType.RUIN_RECREATE, route_elimination),
        Heuristic("rt.ls.2opt", HeuristicType.LOCAL_SEARCH, intra_route_two_opt, uses_depth=True),
        Heuristic("rt.ls.relocate", HeuristicType.LOCAL_SEARCH, inter_route_relocate, uses_depth=True),
        Heuristic("rt.ls.swap", HeuristicType.LOCAL_SEARCH, inter_route_swap, uses_depth=True),
        Heuristic("rt.ls.oropt", HeuristicType.LOCAL_SEARCH, or_opt_routes, uses_depth=True),
        Heuristic("rt.ls.vnd", HeuristicType.LOCAL_SEARCH, vnd_routes, uses_depth=True),
    ]
