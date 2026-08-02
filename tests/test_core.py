"""Tests for the encodings, the budget and the domain barrier."""

from __future__ import annotations

import numpy as np
import pytest

from colimits.core.budget import Budget
from colimits.core.rng import Rng, spawn_seeds
from colimits.core.solution import BinarySolution, GroupingSolution, PermutationSolution, RouteSetSolution


def test_rng_is_reproducible():
    a = [Rng(42).random() for _ in range(5)]
    b = [Rng(42).random() for _ in range(5)]
    assert a == b


def test_rng_streams_are_independent():
    base = Rng(1)
    assert base.spawn(0).seed != base.spawn(1).seed
    seeds = spawn_seeds(7, 10)
    assert len(set(seeds)) == 10


def test_two_distinct_never_repeats():
    rng = Rng(3)
    for _ in range(500):
        i, j = rng.two_distinct(5)
        assert i != j
        assert 0 <= i < 5 and 0 <= j < 5


def test_budget_stops_on_evaluations():
    b = Budget(wall_seconds=1000, evaluations=10).start()
    assert not b.exhausted
    b.charge(10)
    assert b.exhausted
    assert b.fraction_used == 1.0


def test_budget_fraction_uses_the_binding_currency():
    b = Budget(wall_seconds=1000, evaluations=100).start()
    b.charge(50)
    assert 0.49 < b.fraction_used < 0.51


def test_solution_copy_is_deep_and_preserves_cache_state():
    s = PermutationSolution(np.arange(5))
    s.set_objective(3.0)
    t = s.copy()
    t.perm[0] = 99
    assert s.perm[0] == 0
    assert t.objective == 3.0 and not t.dirty


def test_absolute_flag_survives_copy():
    s = BinarySolution(np.zeros(4, dtype=bool))
    s.set_objective(1.0)
    assert s.absolute
    assert s.copy().absolute
    s.clear_absolute()
    assert not s.absolute


def test_invalidate_clears_both_flags():
    s = BinarySolution(np.zeros(4, dtype=bool))
    s.set_objective(1.0)
    s.invalidate()
    assert s.dirty and not s.absolute


def test_grouping_compact_preserves_unassigned_sentinel():
    g = GroupingSolution(np.array([0, 3, 3, -1, 7]), n_groups=8)
    g.compact()
    assert g.assign[3] == -1, "unassigned items must survive compaction"
    assert set(g.assign[g.assign >= 0].tolist()) == {0, 1, 2}
    assert g.n_groups == 3


def test_grouping_compact_is_idempotent():
    g = GroupingSolution(np.array([0, 1, 1, 2]), n_groups=3)
    before = g.assign.copy()
    g.compact()
    g.compact()
    assert np.array_equal(g.assign, before)


def test_route_set_prune_and_locate():
    r = RouteSetSolution([[1, 2], [], [3]], n_customers=3)
    r.prune()
    assert r.n_routes == 2
    assert r.locate(3) == (1, 0)
    assert r.locate(99) == (-1, -1)
    assert sorted(r.customers()) == [1, 2, 3]
