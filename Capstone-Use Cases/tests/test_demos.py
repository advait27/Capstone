"""Tests for the demo suite and the sample data.

The demos are documentation that executes, which means they can rot the same way
prose does. These tests keep them honest: every sample file must still parse,
every demo must still build its instance, and the two demos with ground truth
must still run end to end and pass their own verification checks.

Only the fast ground-truth demos are executed in full. Running all ten takes
several minutes, which belongs in `python demos/run_all_demos.py`, not in a test
suite people are meant to run before every commit.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

DEMOS_DIR = Path(__file__).resolve().parent.parent / "demos"
sys.path.insert(0, str(DEMOS_DIR))

from colimits.instances import loaders  # noqa: E402

SAMPLES = [
    ("tsp_demo.tsp", loaders.load_tsplib, "tsp"),
    ("cvrp_demo.vrp", loaders.load_cvrplib, "cvrp"),
    ("vrptw_demo.txt", loaders.load_solomon, "vrptw"),
    ("pfsp_demo.txt", loaders.load_taillard_pfsp, "pfsp"),
    ("jssp_demo.txt", loaders.load_taillard_jssp, "jssp"),
    ("knapsack_demo.txt", loaders.load_knapsack, "knapsack"),
    ("binpacking_demo.txt", loaders.load_binpacking_falkenauer, "binpacking"),
    ("qap_demo.dat", loaders.load_qaplib, "qap"),
    ("setcover_demo.txt", loaders.load_orlib_scp, "setcover"),
    ("maxcut_demo.txt", loaders.load_gset, "maxcut"),
]

DEMO_MODULES = [
    "demo_01_tsp", "demo_02_cvrp", "demo_03_vrptw", "demo_04_flowshop", "demo_05_jobshop",
    "demo_06_knapsack", "demo_07_binpacking", "demo_08_qap", "demo_09_setcover", "demo_10_maxcut",
]


@pytest.mark.parametrize("filename,loader,expected_domain", SAMPLES)
def test_sample_file_parses(filename, loader, expected_domain):
    """Every committed sample file must still load through its real-format parser."""
    domain = loader(DEMOS_DIR / "data" / filename)
    domain.attach_heuristics()
    assert domain.name == expected_domain
    assert domain.size > 0
    assert domain.n_heuristics() >= 5


@pytest.mark.parametrize("module_name", DEMO_MODULES)
def test_demo_builds_its_instance(module_name):
    """Each demo's build() must produce a usable domain without running the search."""
    module = importlib.import_module(module_name)
    domain = module.build()
    domain.attach_heuristics()
    assert domain.size > 0
    assert hasattr(module, "main")


def test_sample_data_is_reproducible(tmp_path, monkeypatch):
    """Regenerating the sample data must reproduce the committed files byte for byte."""
    spec = importlib.util.spec_from_file_location(
        "make_sample_data", DEMOS_DIR / "data" / "make_sample_data.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    monkeypatch.setattr(gen, "HERE", tmp_path)
    for writer in gen.WRITERS:
        fresh = writer()
        committed = DEMOS_DIR / "data" / fresh.name
        assert fresh.read_text() == committed.read_text(), f"{fresh.name} drifted from the generator"


def test_knapsack_loader_round_trips(tmp_path):
    path = tmp_path / "k.txt"
    path.write_text("# comment\n3 10\n60 5\n100 4\n120 6\n")
    domain = loaders.load_knapsack(path)
    assert domain.size == 3
    assert domain.capacity == 10
    assert np.allclose(domain.values, [60, 100, 120])
    assert np.allclose(domain.weights, [5, 4, 6])
    # The textbook answer to this instance: items 1 and 2, value 220, weight 10.
    assert domain.optimal_by_dp() == pytest.approx(220.0)


def test_load_any_dispatches_knapsack(tmp_path):
    path = tmp_path / "k.txt"
    path.write_text("2 5\n10 3\n7 2\n")
    assert loaders.load_any(path, kind="knapsack").size == 2


@pytest.mark.parametrize("module_name", ["demo_06_knapsack", "demo_07_binpacking"])
def test_ground_truth_demos_run_and_verify(module_name, capsys):
    """The two demos with a provable optimum run end to end and pass their checks.

    These are the ones worth executing in the test suite: their assertions
    compare against a proven optimum rather than against themselves, so a
    regression in the objective accounting fails here rather than being reported
    as an improvement.
    """
    module = importlib.import_module(module_name)
    module.main()
    output = capsys.readouterr().out
    assert "[FAIL]" not in output
    assert "PASS" in output


def test_binpacking_demo_instance_has_a_perfect_packing():
    """The triplet construction must actually admit the optimum it claims."""
    module = importlib.import_module("demo_07_binpacking")
    domain = module.build()
    assert domain.size % 3 == 0
    assert domain.sizes.sum() == pytest.approx(domain.capacity * (domain.size // 3))
    assert domain.lower_bound == domain.size // 3


def test_knapsack_demo_instance_is_strongly_correlated():
    module = importlib.import_module("demo_06_knapsack")
    domain = module.build()
    # value = weight + 20 for every item, the family that defeats greedy density.
    assert np.allclose(domain.values - domain.weights, 20.0)
