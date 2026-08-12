"""Use case 1: Travelling Salesman Problem.

Visit every city once and return to the start, at minimum total distance. The
reference problem of the whole field, and the one where a specialised local
search is hardest to beat, which is exactly why it is worth showing first.

Sample data: `data/tsp_demo.tsp`, 20 cities in TSPLIB EUC_2D format. Swap in a
real TSPLIB file (`pr76.tsp`, `kroA100.tsp`) by changing one line.

Run:  python demos/demo_01_tsp.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.core.rng import Rng
from colimits.instances.loaders import load_tsplib

INSTANCE = DATA / "tsp_demo.tsp"


def build():
    return load_tsplib(INSTANCE)


def main() -> None:
    banner("01", "TRAVELLING SALESMAN PROBLEM",
           "minimise closed-tour length over 20 cities  ·  encoding: permutation")

    domain = build()
    domain.attach_heuristics()
    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (TSPLIB EUC_2D)"),
        ("cities", domain.size),
        ("encoding", domain.encoding.value),
        ("low-level heuristics", domain.n_heuristics()),
        ("objective", "minimise total euclidean distance"),
    ])

    # Constructive starting point, so the search has something to improve on.
    rng = Rng(1)
    domain.set_memory_size(2)
    nn_value = domain.initialise_solution(0, rng, greedy=True)
    random_value = domain.initialise_solution(1, rng, greedy=False)
    section("Starting points")
    facts([
        ("random tour", f"{random_value:,.1f}"),
        ("nearest neighbour", f"{nn_value:,.1f}   ({100 * (random_value - nn_value) / random_value:.0f}% better)"),
    ])

    results = compare(build)
    report(results, note="The TSP is where hand-built local search is strongest: 2-opt and Or-opt "
                         "have exact constant-time move costs here, so specialists get many more "
                         "moves per second than they do on the constrained variants.")

    growth = scaling_probe("tsp", sizes=(100, 400, 1200))
    report_scaling(growth, note="Everything agrees on 20 cities. The differences only appear once the "
                                "instance is large enough that no solver can finish exploring, which is "
                                "the regime the capstone is actually about.")

    # Show the actual tour, not just its length.
    solved, result = best_solution(build, "uphh")
    tour = result.solution.perm
    section("Best tour found")
    print("  " + " -> ".join(str(int(c)) for c in tour[:12]) + " -> ... -> " + str(int(tour[0])))
    print(f"  length {result.best_reported:,.2f}")

    ref = results.attrs["reference"]
    checks([
        ("every city visited exactly once", solved.is_feasible(result.solution)),
        ("tour is a permutation of 0..n-1",
         sorted(tour.tolist()) == list(range(solved.size))),
        ("no solver beat the valid lower bound", bool(results["best"].min() >= ref - 1e-6)),
        ("every run returned a feasible tour", bool(results["feasible"].all())),
        ("search improved on the constructive start", bool(results["best"].min() < nn_value)),
    ])
    save("demo_01_tsp", results)


if __name__ == "__main__":
    main()
