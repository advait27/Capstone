"""Use case 10: Maximum Cut.

Split the vertices of a weighted graph into two sides so that the total weight
of edges crossing the split is as large as possible. Unconstrained, so every bit
vector is a valid answer, which makes it the easiest domain to *move around in*
and one of the hardest to finish: the number of local optima is enormous.

Max-cut is where sparsity pays. Flipping one vertex changes the cut by a signed
sum over its incident edges only, so a full steepest-descent scan costs O(edges)
rather than O(n * edges). Without that, the larger instances in the study would
be unreachable.

Sample data: `data/maxcut_demo.txt`, 25 vertices in G-set format with +/-1 weights.

Run:  python demos/demo_10_maxcut.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.core.rng import Rng
from colimits.instances.loaders import load_gset

INSTANCE = DATA / "maxcut_demo.txt"


def build():
    return load_gset(INSTANCE)


def main() -> None:
    banner("10", "MAXIMUM CUT",
           "maximise the weight of edges crossing a partition  ·  encoding: binary")

    domain = build()
    domain.attach_heuristics()
    positive = int((domain.weights > 0).sum())

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (G-set format)"),
        ("vertices", domain.n_vertices),
        ("edges", len(domain.weights)),
        ("weights", f"{positive} positive, {len(domain.weights) - positive} negative"),
        ("mean degree", f"{2 * len(domain.weights) / domain.n_vertices:.1f}"),
        ("trivial upper bound", f"{np.abs(domain.weights).sum():,.0f}  (every edge crossing, unreachable)"),
        ("constraints", "none: every partition is feasible"),
    ])

    rng = Rng(1)
    domain.set_memory_size(2)
    greedy_cut = -domain.initialise_solution(0, rng, greedy=True)
    random_cut = -domain.initialise_solution(1, rng, greedy=False)
    section("Starting points")
    facts([
        ("random partition", f"cut {random_cut:,.0f}"),
        ("greedy vertex placement", f"cut {greedy_cut:,.0f}"),
    ])

    results = compare(build)
    report(results, note="Signed weights make this harder than the usual all-positive G-set "
                         "instances: a negative edge rewards keeping its endpoints together, so the "
                         "greedy placement rule has genuinely competing objectives.")

    growth = scaling_probe("maxcut", sizes=(200, 800, 2000))
    report_scaling(growth)

    solved, result = best_solution(build, "uphh")
    bits = result.solution.bits
    side_a = np.flatnonzero(bits)
    side_b = np.flatnonzero(~bits)
    crossing = bits[solved.edges[:, 0]] != bits[solved.edges[:, 1]]
    section("Best partition found")
    print(f"  side A ({len(side_a):>2} vertices): {', '.join(str(int(v)) for v in side_a)}")
    print(f"  side B ({len(side_b):>2} vertices): {', '.join(str(int(v)) for v in side_b)}")
    print(f"  edges crossing: {int(crossing.sum())} of {len(solved.weights)}")
    print(f"  cut weight {result.best_reported:,.0f}")

    checks([
        ("cut weight matches an independent recomputation",
         abs(float(solved.weights[crossing].sum()) - result.best_reported) < 1e-6),
        ("cut does not exceed the trivial upper bound",
         result.best_reported <= float(np.abs(solved.weights).sum()) + 1e-6),
        ("search improved on the greedy placement", bool(results["best"].max() >= greedy_cut)),
        ("every run returned a valid partition", bool(results["feasible"].all())),
    ])
    save("demo_10_maxcut", results)


if __name__ == "__main__":
    main()
