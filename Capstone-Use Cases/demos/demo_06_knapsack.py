"""Use case 6: 0/1 Knapsack.

Choose a subset of items maximising total value subject to a weight capacity.

This is the most important demo in the set, and not because the problem is hard.
It is the opposite: knapsack can be solved to *proven optimality* by dynamic
programming, so this is the one use case where a reported gap is exact and where
a solver returning something too good is definitionally a bug rather than a
success. Two real defects in this project were caught here, both of which
inflated results silently while every feasibility check passed.

The instance is deliberately *strongly correlated* (value = weight + constant),
the family that defeats the greedy density rule and is standard as the hard case
in the literature.

Sample data: `data/knapsack_demo.txt`, 30 items.

Run:  python demos/demo_06_knapsack.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.algorithms.exact import lower_bound
from colimits.core.rng import Rng
from colimits.instances.loaders import load_knapsack

INSTANCE = DATA / "knapsack_demo.txt"


def build():
    return load_knapsack(INSTANCE)


def main() -> None:
    banner("06", "0/1 KNAPSACK",
           "maximise value under a weight capacity  ·  encoding: binary  ·  GROUND TRUTH AVAILABLE")

    domain = build()
    domain.attach_heuristics()
    optimum = domain.optimal_by_dp()
    dantzig, _ = lower_bound(domain)

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}"),
        ("items", domain.size),
        ("capacity", f"{domain.capacity:,.0f}  ({100 * domain.capacity / domain.weights.sum():.0f}% of total weight)"),
        ("correlation", "strong (value = weight + 20), the family that defeats density-ordered greedy"),
        ("proven optimum (DP)", f"{optimum:,.0f}"),
        ("Dantzig upper bound", f"{dantzig:,.1f}   (fractional relaxation)"),
    ])

    rng = Rng(1)
    domain.set_memory_size(2)
    greedy = -domain.initialise_solution(0, rng, greedy=True)
    section("Constructive start")
    facts([
        ("greedy by value density", f"{greedy:,.0f}"),
        ("shortfall vs optimum", f"{optimum - greedy:,.0f}  ({100 * (optimum - greedy) / optimum:.2f}%)"),
    ])

    results = compare(build)
    report(results, note="Every gap in this table is exact, because the reference is a proven "
                         "optimum rather than the best anyone happened to find. This is the only "
                         "family in the study where that is true, which is why it is worth keeping.")

    growth = scaling_probe("knapsack", sizes=(100, 500, 2000), correlation="strong")
    report_scaling(growth)

    solved, result = best_solution(build, "uphh")
    bits = result.solution.bits
    chosen = np.flatnonzero(bits)
    weight = float(solved.weights[bits].sum())
    section("Best selection found")
    print(f"  items chosen: {len(chosen)} of {solved.size}   ->  {', '.join(str(int(i)) for i in chosen[:18])}"
          + (" ..." if len(chosen) > 18 else ""))
    print(f"  weight {weight:,.0f} / {solved.capacity:,.0f}   value {result.best_reported:,.0f}")
    print(f"  optimum {optimum:,.0f}   ->  {'MATCHED' if abs(result.best_reported - optimum) < 1e-6 else 'short by ' + format(optimum - result.best_reported, ',.0f')}")

    checks([
        ("selection respects the weight capacity", weight <= solved.capacity + 1e-9),
        ("NO solver exceeded the proven optimum", bool(results["best"].max() <= optimum + 1e-6)),
        ("optimum does not exceed the Dantzig upper bound", optimum <= dantzig + 1e-6),
        ("every run returned a feasible selection", bool(results["feasible"].all())),
        ("at least one solver reached the proven optimum",
         bool(results["best"].max() >= optimum - 1e-6)),
    ])
    save("demo_06_knapsack", results)


if __name__ == "__main__":
    main()
