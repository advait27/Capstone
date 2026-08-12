"""Use case 7: Bin Packing.

Pack every item into as few fixed-capacity bins as possible.

Like knapsack, this demo has ground truth, but it gets it a different way. The
instance is a Falkenauer *triplet*: items were constructed in threes that sum to
exactly the bin capacity, so a perfect packing exists and uses exactly n/3 bins.
Nothing can do better. Any bin above that count is a real, measurable failure.

Bin packing is also the one domain where the natural objective is useless to a
local search. The bin count is integral, so almost every move leaves it
unchanged and the search wanders a plateau with no gradient. The fix used here
is Falkenauer's fitness, which adds a fractional term rewarding bins that are
*fully* packed, making two solutions with the same bin count distinguishable.

Sample data: `data/binpacking_demo.txt`, 24 items, optimum 8 bins.

Run:  python demos/demo_07_binpacking.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.core.rng import Rng
from colimits.instances.loaders import load_binpacking_falkenauer

INSTANCE = DATA / "binpacking_demo.txt"


def build():
    # The triplet construction guarantees the optimum, so we can tell the domain
    # what it is and get exact gaps instead of estimates.
    domain = load_binpacking_falkenauer(INSTANCE)
    domain.best_known = domain.size // 3
    return domain


def main() -> None:
    banner("07", "BIN PACKING",
           "minimise bins used  ·  encoding: grouping  ·  GROUND TRUTH AVAILABLE")

    domain = build()
    domain.attach_heuristics()
    optimum = domain.size // 3

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (Falkenauer triplet)"),
        ("items", domain.size),
        ("bin capacity", f"{domain.capacity:,.0f}"),
        ("total size", f"{domain.sizes.sum():,.0f}"),
        ("material lower bound", f"{domain.lower_bound} bins"),
        ("constructed optimum", f"{optimum} bins, every bin exactly full"),
        ("objective", "Falkenauer fitness: bin count plus a fill term, because a raw count has no gradient"),
    ])

    rng = Rng(1)
    domain.set_memory_size(2)
    domain.initialise_solution(0, rng, greedy=True)
    ffd_bins = domain.bins_used(domain.get_solution(0))
    section("Constructive start")
    facts([("first-fit decreasing", f"{ffd_bins} bins  (the classic 11/9-approximation)")])

    results = compare(build)
    report(results, note="The gap column counts the Falkenauer objective, not bins. The bin counts "
                         "are shown below, and they are what actually matters.")

    growth = scaling_probe("binpacking", sizes=(60, 240, 600), family="triplet")
    report_scaling(growth)

    solved, result = best_solution(build, "uphh")
    sol = result.solution
    sol.compact()
    loads = np.bincount(sol.assign, weights=solved.sizes, minlength=sol.n_groups)
    bins_used = int(sol.n_groups)
    section(f"Best packing found: {bins_used} bins (optimum {optimum})")
    for b, load in enumerate(loads):
        items = np.flatnonzero(sol.assign == b)
        full = "FULL" if abs(load - solved.capacity) < 1e-9 else f"{solved.capacity - load:,.0f} spare"
        print(f"    bin {b}: load {load:>6.0f} / {solved.capacity:,.0f}  [{full:>10}]  "
              f"items {', '.join(str(int(i)) for i in items)}")

    checks([
        ("no bin exceeds its capacity", bool(np.all(loads <= solved.capacity + 1e-9))),
        ("every item is packed exactly once",
         sorted(sol.assign.tolist()) == sorted(np.repeat(np.arange(bins_used), np.bincount(sol.assign)).tolist())),
        ("bin count is at or above the constructed optimum", bins_used >= optimum),
        ("bin count is at or above the material lower bound", bins_used >= solved.lower_bound),
        ("every run returned a feasible packing", bool(results["feasible"].all())),
    ])
    save("demo_07_binpacking", results)


if __name__ == "__main__":
    main()
