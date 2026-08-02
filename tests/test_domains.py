"""Cross-domain invariants.

These are the tests that matter. Each one is parametrised over all ten domains,
because the entire premise of the project is that one set of operators works
everywhere, and a property that holds on nine domains and silently fails on the
tenth would invalidate every cross-domain comparison in the results.

Two of them earned their place by catching real defects during development:

``test_delta_evaluation_matches_full_evaluation``
    caught local searches that wrote an exact objective *and* reported a delta,
    which the barrier then applied on top. The double-counting produced knapsack
    solutions scoring above the proven dynamic-programming optimum.

``test_operators_preserve_feasibility``
    caught a bin-packing swap whose feasibility check was performed after the
    items had already been moved, so it always passed, and a knapsack exchange
    whose rollback restored two bits but not the items that repair had dropped.
"""

from __future__ import annotations

import numpy as np
import pytest

from colimits.algorithms.exact import lower_bound
from colimits.bench.registry import make_instance
from colimits.core.budget import Budget
from colimits.core.domain import HeuristicType
from colimits.core.rng import Rng

SPECS = [
    "tsp:n=60,seed=1",
    "cvrp:n=40,seed=1",
    "vrptw:n=30,seed=1",
    "pfsp:n=15,seed=1,machines=5",
    "jssp:n=6,seed=1,machines=4",
    "knapsack:n=80,seed=1",
    "binpacking:n=50,seed=1",
    "qap:n=15,seed=1",
    "setcover:n=60,seed=1",
    "maxcut:n=80,seed=1",
]


def _prepared(spec: str, seed: int = 5):
    domain = make_instance(spec)
    rng = Rng(seed)
    budget = Budget(wall_seconds=120, evaluations=10**9).start()
    domain.bind_budget(budget)
    domain.set_memory_size(4)
    domain.initialise_solution(0, rng, greedy=True)
    domain.initialise_solution(2, rng, greedy=False)
    return domain, rng


def _apply(domain, h, rng, src=0, dst=1):
    if domain.heuristics[h].kind is HeuristicType.CROSSOVER:
        return domain.apply_crossover(h, src, 2, dst, rng)
    return domain.apply_heuristic(h, src, dst, rng)


@pytest.mark.parametrize("spec", SPECS)
def test_domain_constructs_with_a_full_portfolio(spec):
    domain, _ = _prepared(spec)
    assert domain.n_heuristics() >= 5
    assert domain.heuristics_of_type(HeuristicType.LOCAL_SEARCH)
    assert domain.heuristics_of_type(HeuristicType.MUTATION) or domain.heuristics_of_type(
        HeuristicType.RUIN_RECREATE
    )


@pytest.mark.parametrize("spec", SPECS)
def test_greedy_start_is_no_worse_than_random(spec):
    domain, rng = _prepared(spec)
    greedy = domain.get_objective(0)
    randoms = [domain.initialise_solution(3, Rng(s), greedy=False) for s in range(8)]
    assert greedy <= max(randoms) + 1e-9, "constructive heuristic should beat the worst random start"


@pytest.mark.parametrize("spec", SPECS)
def test_operators_preserve_feasibility(spec):
    domain, rng = _prepared(spec)
    for _ in range(6):
        for h in range(domain.n_heuristics()):
            _apply(domain, h, rng)
            solution = domain.get_solution(1)
            assert domain.is_feasible(solution), f"{domain.heuristic_name(h)} produced an infeasible solution"
            domain.copy_solution(1, 0)


@pytest.mark.parametrize("spec", SPECS)
def test_delta_evaluation_matches_full_evaluation(spec):
    """The cached objective must always equal a from-scratch evaluation."""
    domain, rng = _prepared(spec)
    for _ in range(10):
        for h in range(domain.n_heuristics()):
            cached = _apply(domain, h, rng)
            truth = domain.evaluate(domain.get_solution(1))
            assert cached == pytest.approx(truth, rel=1e-9, abs=1e-6), (
                f"{domain.heuristic_name(h)} on {domain.name}: cached {cached} != true {truth}"
            )
            domain.copy_solution(1, 0)


@pytest.mark.parametrize("spec", SPECS)
def test_local_search_never_worsens_the_solution(spec):
    domain, rng = _prepared(spec)
    for h in domain.heuristics_of_type(HeuristicType.LOCAL_SEARCH):
        for _ in range(4):
            before = domain.get_objective(0)
            after = domain.apply_heuristic(h, 0, 1, rng)
            assert after <= before + 1e-6, f"{domain.heuristic_name(h)} worsened the objective"


@pytest.mark.parametrize("spec", SPECS)
def test_copy_solution_is_independent(spec):
    domain, rng = _prepared(spec)
    domain.copy_solution(0, 1)
    assert domain.get_objective(0) == pytest.approx(domain.get_objective(1))
    for h in range(domain.n_heuristics()):
        _apply(domain, h, rng, src=1, dst=1)
    fresh = domain.evaluate(domain.get_solution(0))
    assert domain.get_objective(0) == pytest.approx(fresh, rel=1e-9, abs=1e-6)


@pytest.mark.parametrize("spec", SPECS)
def test_lower_bound_is_valid(spec):
    """No feasible solution may beat the reported bound."""
    domain, rng = _prepared(spec)
    bound, kind = lower_bound(domain)
    if bound is None:
        pytest.skip(f"no bound implemented: {kind}")
    reported = domain.report_value(domain.get_objective(0))
    if domain.sense.value == "max":
        assert reported <= bound + 1e-6, f"solution beats the upper bound ({kind})"
    else:
        assert reported >= bound - 1e-6, f"solution beats the lower bound ({kind})"


def test_knapsack_heuristics_never_beat_the_dp_optimum():
    """The sharpest available correctness check in the whole suite.

    Knapsack has a proven optimum from dynamic programming. Any search result
    above it is definitionally a bug -- an infeasible solution scored as
    feasible, or an objective miscomputed. This test is what surfaced the
    double-counted delta.
    """
    from colimits.algorithms.metaheuristics import BASELINE_SOLVERS
    from colimits.hyper.uphh import UPHH

    domain = make_instance("knapsack:n=150,seed=4")
    optimum = domain.optimal_by_dp()
    assert optimum is not None

    solvers = [cls() for cls in BASELINE_SOLVERS.values()] + [UPHH()]
    for solver in solvers:
        fresh = make_instance("knapsack:n=150,seed=4")
        result = solver.solve(fresh, Budget(wall_seconds=0.6, evaluations=10**9), seed=2)
        assert result.feasible, f"{solver.name} returned an infeasible knapsack"
        assert result.best_reported <= optimum + 1e-6, (
            f"{solver.name} reported {result.best_reported} above the proven optimum {optimum}"
        )


def test_binpacking_never_uses_fewer_bins_than_the_material_bound():
    domain = make_instance("binpacking:n=90,seed=2,family=triplet")
    rng = Rng(1)
    domain.set_memory_size(2)
    domain.initialise_solution(0, rng, greedy=True)
    solution = domain.get_solution(0)
    assert domain.bins_used(solution) >= domain.lower_bound
    assert domain.is_feasible(solution)


def test_jssp_encoding_is_always_a_valid_multiset():
    domain = make_instance("jssp:n=6,seed=3,machines=4")
    rng = Rng(9)
    domain.set_memory_size(3)
    domain.initialise_solution(0, rng, greedy=True)
    domain.initialise_solution(2, rng, greedy=False)  # crossover partner
    for _ in range(20):
        for h in range(domain.n_heuristics()):
            _apply(domain, h, rng)
            counts = np.bincount(domain.get_solution(1).perm, minlength=domain.n_jobs)
            assert np.all(counts == domain.n_ops), f"{domain.heuristic_name(h)} broke the operation multiset"
            domain.copy_solution(1, 0)
