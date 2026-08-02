"""Tests for the solvers, the hyper-heuristic components and the runner."""

from __future__ import annotations

import numpy as np
import pytest

from colimits.algorithms.metaheuristics import BASELINE_SOLVERS
from colimits.bench.registry import list_solvers, make_instance, make_solver, parse_instance_spec
from colimits.bench.runner import ExperimentConfig, run_experiment, run_single
from colimits.core.budget import Budget
from colimits.core.rng import Rng
from colimits.hyper.acceptance import ACCEPTANCE_CRITERIA
from colimits.hyper.credit import CREDIT_POLICIES
from colimits.hyper.features import SearchState
from colimits.hyper.uphh import UPHH, UPHH_VARIANTS

QUICK_SPECS = ["tsp:n=40,seed=1", "knapsack:n=60,seed=1", "binpacking:n=40,seed=1", "maxcut:n=50,seed=1"]


@pytest.mark.parametrize("name", sorted(BASELINE_SOLVERS))
@pytest.mark.parametrize("spec", QUICK_SPECS)
def test_every_solver_runs_on_every_encoding(name, spec):
    domain = make_instance(spec)
    result = make_solver(name).solve(domain, Budget(wall_seconds=0.4, evaluations=10**9), seed=1)
    assert np.isfinite(result.best)
    assert result.feasible
    assert result.evaluations > 0
    assert result.trace, "every run should record at least one trace point"


@pytest.mark.parametrize("variant", sorted(UPHH_VARIANTS))
def test_every_uphh_variant_runs(variant):
    domain = make_instance("tsp:n=50,seed=2")
    result = make_solver(variant).solve(domain, Budget(wall_seconds=0.5, evaluations=10**9), seed=1)
    assert np.isfinite(result.best)
    assert result.solver == variant
    assert result.extra["n_arms"] > 0


def test_solvers_beat_random_search_on_average():
    """A weak but non-negotiable bar: search must beat sampling."""
    for spec in ["tsp:n=80,seed=3", "qap:n=15,seed=3"]:
        rand = run_single("random", spec, None, 1, seconds=0.6).best
        for name in ["ils", "sa", "uphh"]:
            got = run_single(name, spec, None, 1, seconds=0.6).best
            assert got < rand, f"{name} failed to beat random search on {spec}"


@pytest.mark.parametrize("solver", ["ils", "sa", "alns", "uphh"])
def test_results_are_reproducible_under_an_evaluation_budget(solver):
    """Exact reproducibility holds when the evaluation currency binds.

    The wall-clock currency cannot give bit-identical reruns for any
    budget-aware algorithm, and UPHH is budget-aware by design: it forecasts how
    many iterations it can afford and sizes its operator portfolio accordingly.
    Under a time limit that forecast depends on machine load, so two runs of the
    same seed can legitimately diverge.

    The fix is not to make the algorithm time-blind, which would cost real
    performance, but to key every budget-aware decision off ``fraction_used``.
    That quantity is driven by whichever currency binds, so when the run is
    bounded by evaluations rather than seconds -- as it is here, with a wall
    limit far too generous to trigger -- the whole algorithm becomes
    deterministic. This is why the study reports both currencies and why any
    claim meant to survive different hardware is stated in evaluations.
    """
    kwargs = dict(seconds=120.0, max_evaluations=4000)
    a = run_single(solver, "tsp:n=60,seed=1", None, 77, **kwargs)
    b = run_single(solver, "tsp:n=60,seed=1", None, 77, **kwargs)
    assert a.best == pytest.approx(b.best, rel=1e-12), (
        f"{solver}: identical seeds under an evaluation budget must reproduce exactly"
    )


def test_evaluation_budget_is_respected():
    result = run_single("sa", "tsp:n=60,seed=1", None, 1, seconds=60.0, max_evaluations=2000)
    assert result.evaluations <= 2000 * 1.5, "solver overran the evaluation budget"
    assert result.seconds < 60.0


@pytest.mark.parametrize("policy", sorted(CREDIT_POLICIES))
def test_credit_policies_converge_on_the_best_arm(policy):
    """A policy that cannot find a clearly dominant arm is not learning."""
    rng = Rng(0)
    bandit = CREDIT_POLICIES[policy](4)
    true_means = [0.05, 0.05, 0.9, 0.05]
    for _ in range(800):
        arm = bandit.select(rng)
        bandit.update(arm, true_means[arm] + 0.05 * rng.random())
    snapshot = bandit.snapshot()
    assert int(np.argmax(snapshot["counts"])) == 2, f"{policy} did not concentrate on the best arm"


@pytest.mark.parametrize("name", sorted(ACCEPTANCE_CRITERIA))
def test_acceptance_criteria_always_accept_improvements(name):
    criterion = ACCEPTANCE_CRITERIA[name]()
    criterion.reset(100.0)
    rng = Rng(1)
    assert criterion.accept(current=100.0, candidate=50.0, best=50.0, progress=0.5, rng=rng)


def test_strict_descent_rejects_worsening_moves():
    criterion = ACCEPTANCE_CRITERIA["improving"]()
    assert not criterion.accept(100.0, 101.0, 100.0, 0.5, Rng(1))


def test_late_acceptance_is_more_permissive_than_strict_descent():
    lahc = ACCEPTANCE_CRITERIA["lahc"](length=5)
    lahc.reset(100.0)
    rng = Rng(2)
    for value in [90.0, 80.0, 70.0, 60.0, 50.0]:
        lahc.accept(value, value, value, 0.1, rng)
        lahc.observe(value)
    # The history now holds [90, 80, 70, 60, 50] and the cursor has wrapped to
    # the oldest entry, 90. A candidate of 85 is worse than the current 50 --
    # strict descent would reject it -- but better than the value the search
    # held five steps ago, so late acceptance lets it through.
    assert lahc.accept(current=50.0, candidate=85.0, best=50.0, progress=0.1, rng=rng)
    assert not lahc.accept(current=50.0, candidate=95.0, best=50.0, progress=0.1, rng=rng)


def test_search_state_context_distinguishes_phases():
    early = SearchState(stagnation_scale=100)
    early.update(0.05, 0, 10.0, 10.0)
    late_stuck = SearchState(stagnation_scale=100)
    late_stuck.update(0.9, 500, 12.0, 10.0)
    assert early.context() != late_stuck.context()
    assert 0 <= early.context() < 6 and 0 <= late_stuck.context() < 6


def test_uphh_uses_a_range_of_arms_not_just_one():
    """Adaptive selection should concentrate without collapsing entirely."""
    domain = make_instance("tsp:n=80,seed=1")
    solver = UPHH()
    solver.solve(domain, Budget(wall_seconds=1.2, evaluations=10**9), seed=1)
    usage = solver._arm_usage
    assert len(usage) >= 3, "controller collapsed onto too few arms"
    top_share = max(usage.values()) / sum(usage.values())
    assert top_share < 0.95, "controller stopped exploring entirely"


def test_parse_instance_spec_casts_types():
    family, kwargs = parse_instance_spec("tsp:n=500,seed=3,structure=clustered")
    assert family == "tsp"
    assert kwargs == {"n": 500, "seed": 3, "structure": "clustered"}


def test_registry_lists_and_builds_everything():
    for name in list_solvers():
        assert make_solver(name) is not None
    with pytest.raises(KeyError):
        make_solver("does-not-exist")


def test_experiment_produces_a_tidy_frame_with_references():
    config = ExperimentConfig(
        solvers=["ils", "uphh"],
        instances=["tsp:seed=1", "knapsack:seed=1"],
        sizes=[40],
        repetitions=2,
        seconds=0.3,
        verbose=False,
    )
    frame = run_experiment(config)
    assert not frame.empty
    for column in ["solver", "domain", "instance", "objective", "gap_to_reference_pct", "reference_kind"]:
        assert column in frame.columns
    assert frame["gap_to_reference_pct"].min() >= -1e-6, "no run may beat the reference it defines"
    assert frame.attrs["traces"] is not None
