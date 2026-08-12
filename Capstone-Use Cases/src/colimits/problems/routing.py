"""Routing domains: TSP, CVRP and VRPTW.

These three form a ladder of constraint. The TSP has none beyond visiting every
city once; the CVRP adds vehicle capacity and therefore the decision of how many
vehicles to use; the VRPTW adds time windows, which couple the *order* of visits
to their feasibility rather than merely to their cost.

That ladder is deliberate. Comparing an algorithm's behaviour across the three
isolates the effect of constraint tightness from the effect of instance size,
which is one of the two axes the limits study needs.
"""

from __future__ import annotations

import numpy as np

from ..core.domain import Heuristic, ProblemDomain, Sense
from ..core.rng import Rng
from ..core.solution import Encoding, PermutationSolution, RouteSetSolution
from ..ops.permutation import permutation_heuristics
from ..ops.routes import route_heuristics
from ._distance import Distances

__all__ = ["TSPDomain", "CVRPDomain", "VRPTWDomain"]


# ======================================================================
# TSP
# ======================================================================


class TSPDomain(ProblemDomain):
    """Symmetric Euclidean travelling salesman problem.

    The reference problem of the whole field, and the one where the gap between
    a generic metaheuristic and a specialised solver is widest. Including it
    guarantees the study has at least one domain where the honest answer is
    "hand-built local search wins, and here is by how much".
    """

    name = "tsp"
    encoding = Encoding.PERMUTATION
    sense = Sense.MIN

    def __init__(self, instance_id: str, coords: np.ndarray, best_known: float | None = None) -> None:
        coords = np.asarray(coords, dtype=np.float64)
        super().__init__(instance_id, coords.shape[0], best_known)
        self.dist = Distances(coords)
        self.coords = coords

    # -- core ---------------------------------------------------------

    def random_solution(self, rng: Rng) -> PermutationSolution:
        return PermutationSolution(rng.permutation(self.size).astype(np.int32))

    def greedy_solution(self, rng: Rng) -> PermutationSolution:
        """Nearest-neighbour construction from a random start city."""
        n = self.size
        unvisited = np.ones(n, dtype=bool)
        cur = rng.randint(0, n)
        unvisited[cur] = False
        tour = [cur]
        for _ in range(n - 1):
            cand = np.flatnonzero(unvisited)
            d = self.dist.d_vec(np.full(cand.size, cur, dtype=np.int64), cand)
            cur = int(cand[int(np.argmin(d))])
            unvisited[cur] = False
            tour.append(cur)
        self.charge(n)
        return PermutationSolution(np.asarray(tour, dtype=np.int32))

    def evaluate(self, solution: PermutationSolution) -> float:
        return self.dist.tour_length(solution.perm)

    def is_feasible(self, solution: PermutationSolution) -> bool:
        return np.array_equal(np.sort(solution.perm), np.arange(self.size))

    # -- incremental evaluation ---------------------------------------

    def delta_two_opt(self, sol: PermutationSolution, i: int, j: int) -> float:
        """Exact cost change from reversing the tour segment ``[i, j]``."""
        n = self.size
        if i <= 0 and j >= n - 1:
            return 0.0  # reversing the whole cycle is a no-op
        p, d = sol.perm, self.dist.d
        a = int(p[(i - 1) % n])
        b = int(p[i])
        c = int(p[j])
        e = int(p[(j + 1) % n])
        if a == c or b == e:
            return 0.0
        return d(a, c) + d(b, e) - d(a, b) - d(c, e)

    def delta_or_opt(self, sol: PermutationSolution, i: int, j: int, seg: int) -> float:
        """Exact cost change from moving the block at ``i`` (length ``seg``) to ``j``."""
        n = self.size
        m = n - seg
        if m < 2 or i + seg > n:
            return 0.0
        p, d = sol.perm, self.dist.d
        first, last = int(p[i]), int(p[i + seg - 1])
        prev = int(p[(i - 1) % n])
        nxt = int(p[(i + seg) % n])
        removal_gain = d(prev, first) + d(last, nxt) - d(prev, nxt)

        pos = j if j < i else j - seg
        pos = max(0, min(pos, m))

        def orig(q: int) -> int:
            q %= m
            return q if q < i else q + seg

        u = int(p[orig(pos - 1)])
        v = int(p[orig(pos)])
        insert_cost = d(u, first) + d(last, v) - d(u, v)
        return insert_cost - removal_gain

    def delta_swap(self, sol: PermutationSolution, i: int, j: int) -> float:
        """Exact cost change from swapping the cities at positions ``i`` and ``j``."""
        n = self.size
        if n < 4 or i == j:
            return 0.0
        if i > j:
            i, j = j, i
        p, d = sol.perm, self.dist.d
        a, b, c = int(p[(i - 1) % n]), int(p[i]), int(p[(i + 1) % n])
        e, f, g = int(p[(j - 1) % n]), int(p[j]), int(p[(j + 1) % n])
        if j == i + 1:
            return d(a, f) + d(f, b) + d(b, g) - (d(a, b) + d(b, f) + d(f, g))
        if i == 0 and j == n - 1:
            return d(f, c) + d(e, b) + d(b, f) - (d(f, b) + d(b, c) + d(e, f))
        return d(a, f) + d(f, c) + d(e, b) + d(b, g) - (d(a, b) + d(b, c) + d(e, f) + d(f, g))

    def insertion_cost(self, seq: list[int], item: int, pos: int) -> float:
        """Cost of splicing ``item`` into position ``pos`` of a partial tour."""
        if not seq:
            return 0.0
        d = self.dist.d
        u = int(seq[(pos - 1) % len(seq)])
        v = int(seq[pos % len(seq)])
        return d(u, item) + d(item, v) - d(u, v)

    def build_heuristics(self):
        return permutation_heuristics(include_crossover=True)


# ======================================================================
# CVRP
# ======================================================================


class CVRPDomain(ProblemDomain):
    """Capacitated vehicle routing.

    Capacity violations are penalised rather than forbidden. Allowing the search
    to pass through infeasible territory is standard practice in the routing
    literature and it matters here: with a hard feasibility filter, most of the
    ruin-and-recreate portfolio would be rejected outright on tight instances
    and the search would stall in exactly the regime the study cares about.
    """

    name = "cvrp"
    encoding = Encoding.ROUTES
    sense = Sense.MIN

    def __init__(
        self,
        instance_id: str,
        coords: np.ndarray,
        demand: np.ndarray,
        capacity: float,
        n_vehicles: int | None = None,
        best_known: float | None = None,
        capacity_penalty: float | None = None,
    ) -> None:
        coords = np.asarray(coords, dtype=np.float64)
        super().__init__(instance_id, coords.shape[0] - 1, best_known)
        self.coords = coords
        self.dist = Distances(coords)
        self.demand = np.asarray(demand, dtype=np.float64)
        self.capacity = float(capacity)
        self.n_vehicles = n_vehicles
        span = float(np.ptp(coords[:, 0]) + np.ptp(coords[:, 1])) or 1.0
        self.capacity_penalty = capacity_penalty if capacity_penalty is not None else 10.0 * span
        self._neighbours = None

    # -- core ---------------------------------------------------------

    def route_cost(self, route: list[int]) -> float:
        """Distance of one route plus its penalised capacity overflow."""
        if not route:
            return 0.0
        cost = self.dist.path_length_with_depot(route, depot=0)
        load = float(self.demand[np.asarray(route, dtype=np.int64)].sum())
        if load > self.capacity:
            cost += self.capacity_penalty * (load - self.capacity) / self.capacity
        return cost

    def fleet_penalty(self, n_routes: int) -> float:
        if self.n_vehicles is None or n_routes <= self.n_vehicles:
            return 0.0
        return self.capacity_penalty * (n_routes - self.n_vehicles)

    def evaluate(self, solution: RouteSetSolution) -> float:
        return sum(self.route_cost(r) for r in solution.routes) + self.fleet_penalty(
            len([r for r in solution.routes if r])
        )

    def random_solution(self, rng: Rng) -> RouteSetSolution:
        """Random customer order, cut into routes whenever capacity fills."""
        order = rng.permutation(self.size).astype(np.int32) + 1
        routes, cur, load = [], [], 0.0
        for c in order:
            dc = float(self.demand[c])
            if cur and load + dc > self.capacity:
                routes.append(cur)
                cur, load = [], 0.0
            cur.append(int(c))
            load += dc
        if cur:
            routes.append(cur)
        return RouteSetSolution(routes, self.size)

    def greedy_solution(self, rng: Rng) -> RouteSetSolution:
        """Clarke-Wright savings construction (parallel version)."""
        n = self.size
        routes = {i: [i] for i in range(1, n + 1)}
        load = {i: float(self.demand[i]) for i in range(1, n + 1)}
        d = self.dist.d

        savings = []
        neigh = self._neighbour_lists(min(20, n - 1))
        for i in range(1, n + 1):
            for j in neigh[i]:
                if j <= i or j == 0:
                    continue
                savings.append((d(i, 0) + d(0, j) - d(i, j), i, j))
        savings.sort(key=lambda t: -t[0])
        self.charge(len(savings) / max(1, n))

        where = {i: i for i in range(1, n + 1)}
        for _, i, j in savings:
            ri, rj = where.get(i), where.get(j)
            if ri is None or rj is None or ri == rj:
                continue
            a, b = routes[ri], routes[rj]
            if load[ri] + load[rj] > self.capacity:
                continue
            merged = None
            if a[-1] == i and b[0] == j:
                merged = a + b
            elif a[0] == i and b[-1] == j:
                merged = b + a
            elif a[-1] == i and b[-1] == j:
                merged = a + b[::-1]
            elif a[0] == i and b[0] == j:
                merged = a[::-1] + b
            if merged is None:
                continue
            routes[ri] = merged
            load[ri] += load[rj]
            for c in b:
                where[c] = ri
            del routes[rj]
        return RouteSetSolution(list(routes.values()), self.size)

    def _neighbour_lists(self, k: int):
        if self._neighbours is None:
            self._neighbours = self.dist.nearest_neighbours(min(k, self.size))
        return self._neighbours

    def relatedness(self, a: int, b: int) -> float:
        """Shaw relatedness: geographic proximity plus demand similarity."""
        dem = abs(float(self.demand[a]) - float(self.demand[b])) / max(1.0, self.capacity)
        return self.dist.d(a, b) + 10.0 * dem

    def is_feasible(self, solution: RouteSetSolution) -> bool:
        seen = sorted(solution.customers())
        return seen == list(range(1, self.size + 1))

    def build_heuristics(self):
        return route_heuristics()


# ======================================================================
# VRPTW
# ======================================================================


class VRPTWDomain(CVRPDomain):
    """Vehicle routing with hard-in-principle, softly-penalised time windows.

    The addition of time windows changes the search landscape qualitatively, not
    just quantitatively. In the CVRP the cost of a route is invariant under
    reversal; under time windows it is not, so half the symmetry that 2-opt
    relies on disappears. This is the domain where generic permutation intuition
    is least transferable, which makes it the sharpest test of a cross-domain
    algorithm.
    """

    name = "vrptw"

    def __init__(
        self,
        instance_id: str,
        coords: np.ndarray,
        demand: np.ndarray,
        capacity: float,
        ready: np.ndarray,
        due: np.ndarray,
        service: np.ndarray,
        n_vehicles: int | None = None,
        best_known: float | None = None,
        time_penalty: float | None = None,
    ) -> None:
        super().__init__(instance_id, coords, demand, capacity, n_vehicles, best_known)
        self.ready = np.asarray(ready, dtype=np.float64)
        self.due = np.asarray(due, dtype=np.float64)
        self.service = np.asarray(service, dtype=np.float64)
        span = float(np.ptp(coords[:, 0]) + np.ptp(coords[:, 1])) or 1.0
        self.time_penalty = time_penalty if time_penalty is not None else 10.0 * span

    def route_cost(self, route: list[int]) -> float:
        """Distance plus penalised capacity overflow and time-window lateness."""
        if not route:
            return 0.0
        d = self.dist.d
        cost = 0.0
        t = 0.0
        load = 0.0
        prev = 0
        lateness = 0.0
        for c in route:
            leg = d(prev, c)
            cost += leg
            t += leg
            if t < self.ready[c]:
                t = float(self.ready[c])
            if t > self.due[c]:
                lateness += t - float(self.due[c])
            t += float(self.service[c])
            load += float(self.demand[c])
            prev = c
        back = d(prev, 0)
        cost += back
        t += back
        if t > self.due[0]:
            lateness += t - float(self.due[0])
        if load > self.capacity:
            cost += self.capacity_penalty * (load - self.capacity) / self.capacity
        if lateness > 0:
            cost += self.time_penalty * lateness / max(1.0, float(self.due[0]))
        return cost

    def greedy_solution(self, rng: Rng) -> RouteSetSolution:
        """Solomon-style sequential insertion by earliest due date."""
        order = np.argsort(self.due[1:]) + 1
        routes: list[list[int]] = []
        for c in order:
            placed = False
            for r in routes:
                r.append(int(c))
                if self.route_cost(r) < self.time_penalty:
                    placed = True
                    break
                r.pop()
            if not placed:
                routes.append([int(c)])
        self.charge(self.size)
        return RouteSetSolution(routes, self.size)

    def relatedness(self, a: int, b: int) -> float:
        dem = abs(float(self.demand[a]) - float(self.demand[b])) / max(1.0, self.capacity)
        tw = abs(float(self.ready[a]) - float(self.ready[b])) / max(1.0, float(self.due[0]))
        return self.dist.d(a, b) + 10.0 * dem + 10.0 * tw
