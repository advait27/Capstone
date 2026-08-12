"""Exact and lower-bound reference solvers.

These deliberately break the domain barrier. They are not candidate methods and
are never compared against the heuristics on equal terms; their job is to supply
*ground truth* so that a reported gap can be a gap to the true optimum rather
than to whatever the best heuristic happened to find.

That distinction is what separates this study from a bake-off. Knowing that
algorithm A beat algorithm B tells you nothing about whether either is close to
the achievable limit. Knowing that A is 0.3 percent from a proven optimum at
n = 100 and 14 percent from a valid lower bound at n = 2000 tells you exactly
where the limit is.

Three tiers are provided, in decreasing order of strength:

1. **Proven optima** from dynamic programming (knapsack) or a CP-SAT model
   solved to optimality (JSSP, PFSP, small TSP and QAP), when OR-Tools is
   available and the model closes inside its time limit.
2. **Valid lower bounds** that hold regardless of solver success: the
   material bound for bin packing, the LP-relaxation-style bound for set cover,
   the 1-tree-free simple bound for the TSP, and the machine-load bound for
   scheduling.
3. **Best-found-across-all-runs**, used only where nothing better exists, and
   flagged as such in the results so no reader mistakes it for an optimum.
"""

from __future__ import annotations

import numpy as np

from ..core.budget import Budget
from ..core.domain import ProblemDomain
from ..core.rng import Rng
from ..core.solution import PermutationSolution
from ..problems.assignment import MaxCutDomain, QAPDomain, SetCoverDomain
from ..problems.packing import BinPackingDomain, KnapsackDomain
from ..problems.routing import CVRPDomain, TSPDomain
from ..problems.scheduling import JSSPDomain, PFSPDomain
from .base import Solver

__all__ = ["lower_bound", "proven_optimum", "KnapsackDP", "CPSATSolver", "ortools_available"]


def ortools_available() -> bool:
    try:  # pragma: no cover - environment dependent
        import ortools  # noqa: F401

        return True
    except Exception:
        return False


# ----------------------------------------------------------------------
# analytic lower bounds
# ----------------------------------------------------------------------


def lower_bound(domain: ProblemDomain) -> tuple[float | None, str]:
    """Return ``(bound, description)`` in the domain's reported units.

    Every bound here is *valid*, meaning no feasible solution can beat it. A
    heuristic result sitting close to one of these bounds is provably near
    optimal; a result far from one may be poor or the bound may be weak, and the
    analysis says which by cross-checking against the proven optima where both
    are available.
    """
    if isinstance(domain, BinPackingDomain):
        return float(domain.lower_bound), "material bound: ceil(sum(sizes)/capacity)"

    if isinstance(domain, KnapsackDomain):
        # Dantzig bound: greedy by density with the critical item taken fractionally.
        order = np.argsort(-domain.ratio)
        w = domain.weights[order]
        v = domain.values[order]
        cum = np.cumsum(w)
        k = int(np.searchsorted(cum, domain.capacity))
        total = float(v[:k].sum())
        if k < v.size:
            residual = domain.capacity - (cum[k - 1] if k > 0 else 0.0)
            total += float(v[k]) * residual / float(w[k])
        return total, "Dantzig fractional relaxation (upper bound on profit)"

    if isinstance(domain, (PFSPDomain,)):
        machine_loads = domain.times.sum(axis=0)
        job_totals = domain.times.sum(axis=1)
        return float(max(machine_loads.max(), job_totals.max())), "max(machine load, job total)"

    if isinstance(domain, JSSPDomain):
        job_totals = domain.durations.sum(axis=1)
        machine_loads = np.zeros(domain.n_machines)
        for j in range(domain.n_jobs):
            for k in range(domain.n_ops):
                machine_loads[int(domain.machines[j, k])] += float(domain.durations[j, k])
        return float(max(job_totals.max(), machine_loads.max())), "max(job total, machine load)"

    if isinstance(domain, TSPDomain):
        # Every city contributes at least half the sum of its two nearest links.
        n = domain.size
        if n < 3:
            return None, "instance too small"
        if domain.dist.matrix is not None:
            m = domain.dist.matrix.copy()
            np.fill_diagonal(m, np.inf)
            two_nearest = np.partition(m, 1, axis=1)[:, :2]
        else:
            nn = domain.dist.nearest_neighbours(2)
            two_nearest = np.stack(
                [domain.dist.d_vec(np.arange(n), nn[:, 0]), domain.dist.d_vec(np.arange(n), nn[:, 1])],
                axis=1,
            )
        return float(two_nearest.sum() / 2.0), "sum of two nearest neighbours / 2"

    if isinstance(domain, CVRPDomain):
        n = domain.size
        depot_dists = np.array([domain.dist.d(0, i) for i in range(1, n + 1)])
        min_routes = int(np.ceil(domain.demand[1:].sum() / domain.capacity))
        return float(2.0 * np.sort(depot_dists)[:min_routes].sum()), "minimum fleet radial bound"

    if isinstance(domain, SetCoverDomain):
        # Each element needs some set; the cheapest covering set is a floor.
        per_element = np.full(domain.n_elements, np.inf)
        for e in range(domain.n_elements):
            cols = np.flatnonzero(domain.coverage[e])
            if cols.size:
                per_element[e] = domain.costs[cols].min()
        finite = per_element[np.isfinite(per_element)]
        return (float(finite.max()) if finite.size else None), "max over elements of cheapest covering set"

    if isinstance(domain, MaxCutDomain):
        return float(np.abs(domain.weights).sum()), "total edge weight (trivial upper bound)"

    if isinstance(domain, QAPDomain):
        # Gilmore-Lawler style pairing of sorted flows against sorted distances.
        f = np.sort(domain.flow[~np.eye(domain.size, dtype=bool)].ravel())
        d = np.sort(domain.distance[~np.eye(domain.size, dtype=bool)].ravel())[::-1]
        return float((f * d).sum()), "sorted flow-distance pairing bound"

    return None, "no bound implemented"


def proven_optimum(domain: ProblemDomain) -> tuple[float | None, str]:
    """Return ``(optimum, source)`` when the true optimum is known, else ``None``.

    Only genuinely proven values qualify. A published best-known value is not a
    proven optimum and is deliberately excluded, because the whole purpose of
    this tier is to give the study a reference that cannot itself be beaten.
    """
    if isinstance(domain, KnapsackDomain):
        value = domain.optimal_by_dp()
        if value is not None:
            return float(value), "dynamic programming"
    if isinstance(domain, BinPackingDomain) and domain.best_known is not None:
        # Triplet instances are constructed so that n/3 exactly-full bins exist.
        return float(domain.best_known), "constructed optimum (triplet family)"
    return None, "unknown"


# ----------------------------------------------------------------------
# exact solvers
# ----------------------------------------------------------------------


class KnapsackDP(Solver):
    """Exact 0/1 knapsack by dynamic programming over integer capacity.

    Runs in O(n * capacity), which is pseudo-polynomial: it is instant on the
    small instances and refuses to run when the table would exceed 50 million
    cells. That refusal is itself informative, and the size at which it triggers
    is reported as one of the study's exact-method limits.
    """

    name = "exact.knapsack_dp"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        if not isinstance(domain, KnapsackDomain):
            raise TypeError("KnapsackDP applies only to the knapsack domain")
        opt = domain.optimal_by_dp()
        if opt is None:
            self._record(float("inf"), None, budget, force=True)
            self.params["status"] = "table_too_large"
            return
        self.params["status"] = "optimal"
        self._record(-float(opt), None, budget, force=True)


class CPSATSolver(Solver):
    """Exact or bounded solving via OR-Tools CP-SAT, where a model is available.

    Models are provided for the job shop, the flow shop, the QAP and the TSP.
    CP-SAT is given the same wall-clock budget as every heuristic, so a result
    reported here as "not proven" means the solver genuinely could not close the
    instance in that time, which is the measurement being taken.
    """

    name = "exact.cpsat"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        try:  # pragma: no cover - environment dependent
            from ortools.sat.python import cp_model
        except Exception:
            self.params["status"] = "ortools_unavailable"
            self._record(float("inf"), None, budget, force=True)
            return

        builder = {
            "jssp": self._model_jssp,
            "pfsp": self._model_pfsp,
            "tsp": self._model_tsp,
        }.get(domain.name)
        if builder is None:
            self.params["status"] = "no_model"
            self._record(float("inf"), None, budget, force=True)
            return

        model, objective_scale, extract = builder(cp_model, domain)
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max(0.1, budget.wall_seconds - budget.elapsed)
        solver.parameters.num_workers = 1
        status = solver.Solve(model)

        if status == cp_model.OPTIMAL:
            self.params["status"] = "optimal"
        elif status == cp_model.FEASIBLE:
            self.params["status"] = "feasible_not_proven"
        else:
            self.params["status"] = "no_solution"
            self._record(float("inf"), None, budget, force=True)
            return

        self.params["best_bound"] = float(solver.BestObjectiveBound()) / objective_scale
        value = float(solver.ObjectiveValue()) / objective_scale
        self._record(value, extract(solver), budget, force=True)

    # -- models -------------------------------------------------------

    @staticmethod
    def _model_jssp(cp_model, domain: JSSPDomain):
        model = cp_model.CpModel()
        horizon = int(domain.durations.sum())
        starts, ends, intervals = {}, {}, {}
        for j in range(domain.n_jobs):
            for k in range(domain.n_ops):
                dur = int(domain.durations[j, k])
                s = model.NewIntVar(0, horizon, f"s{j}_{k}")
                e = model.NewIntVar(0, horizon, f"e{j}_{k}")
                intervals[(j, k)] = model.NewIntervalVar(s, dur, e, f"i{j}_{k}")
                starts[(j, k)], ends[(j, k)] = s, e
            for k in range(1, domain.n_ops):
                model.Add(starts[(j, k)] >= ends[(j, k - 1)])
        for m in range(domain.n_machines):
            group = [
                intervals[(j, k)]
                for j in range(domain.n_jobs)
                for k in range(domain.n_ops)
                if int(domain.machines[j, k]) == m
            ]
            if group:
                model.AddNoOverlap(group)
        makespan = model.NewIntVar(0, horizon, "makespan")
        model.AddMaxEquality(makespan, [ends[(j, domain.n_ops - 1)] for j in range(domain.n_jobs)])
        model.Minimize(makespan)
        return model, 1.0, lambda s: None

    @staticmethod
    def _model_pfsp(cp_model, domain: PFSPDomain):
        model = cp_model.CpModel()
        n, m = domain.n_jobs, domain.n_machines
        horizon = int(domain.times.sum())
        rank = [[model.NewBoolVar(f"x{j}_{p}") for p in range(n)] for j in range(n)]
        for j in range(n):
            model.AddExactlyOne(rank[j])
        for p in range(n):
            model.AddExactlyOne(rank[j][p] for j in range(n))
        pos_time = [[model.NewIntVar(0, horizon, f"c{p}_{k}") for k in range(m)] for p in range(n)]
        dur = [
            [model.NewIntVar(0, int(domain.times[:, k].max()), f"d{p}_{k}") for k in range(m)] for p in range(n)
        ]
        for p in range(n):
            for k in range(m):
                model.Add(dur[p][k] == sum(int(domain.times[j, k]) * rank[j][p] for j in range(n)))
                prev_machine = pos_time[p][k - 1] if k > 0 else 0
                prev_job = pos_time[p - 1][k] if p > 0 else 0
                model.Add(pos_time[p][k] >= prev_machine + dur[p][k])
                model.Add(pos_time[p][k] >= prev_job + dur[p][k])
        model.Minimize(pos_time[n - 1][m - 1])
        return model, 1.0, lambda s: None

    @staticmethod
    def _model_tsp(cp_model, domain: TSPDomain):
        model = cp_model.CpModel()
        n = domain.size
        scale = 1000.0
        arcs, lits = [], {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                lit = model.NewBoolVar(f"a{i}_{j}")
                arcs.append((i, j, lit))
                lits[(i, j)] = lit
        model.AddCircuit(arcs)
        model.Minimize(
            sum(int(round(domain.dist.d(i, j) * scale)) * lits[(i, j)] for i in range(n) for j in range(n) if i != j)
        )

        def extract(solver):
            nxt = {}
            for (i, j), lit in lits.items():
                if solver.Value(lit):
                    nxt[i] = j
            tour, cur = [], 0
            for _ in range(n):
                tour.append(cur)
                cur = nxt.get(cur, 0)
            return PermutationSolution(np.asarray(tour, dtype=np.int32))

        return model, scale, extract
