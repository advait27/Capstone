"""Use case 9: Weighted Set Cover.

Choose the cheapest collection of sets that between them cover every element.
The interesting property for a search algorithm is that the feasible region is
awkward to move around in: switching a single set off usually breaks coverage,
so a naive bit-flip neighbourhood spends most of its time infeasible.

The repair strategy used here is the classic two-phase one: cover greedily by
cost-effectiveness, then strip sets that later additions made redundant. The
second phase matters more than it looks, and the demo shows what it recovers.

Sample data: `data/setcover_demo.txt`, 30 elements and 60 sets, OR-Library format.

Run:  python demos/demo_09_setcover.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.core.rng import Rng
from colimits.core.solution import BinarySolution
from colimits.instances.loaders import load_orlib_scp

INSTANCE = DATA / "setcover_demo.txt"


def build():
    return load_orlib_scp(INSTANCE)


def main() -> None:
    banner("09", "WEIGHTED SET COVER",
           "cover every element at minimum cost  ·  encoding: binary with repair")

    domain = build()
    domain.attach_heuristics()
    sizes = domain.coverage.sum(axis=0)

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (OR-Library scp)"),
        ("elements to cover", domain.n_elements),
        ("candidate sets", domain.n_sets),
        ("set cost range", f"{domain.costs.min():,.0f} to {domain.costs.max():,.0f}"),
        ("elements per set", f"{sizes.mean():.1f} on average, up to {sizes.max()}"),
        ("density", f"{100 * domain.coverage.mean():.1f}% of the incidence matrix is set"),
    ])

    # Show what the redundancy-stripping phase of repair is worth.
    rng = Rng(1)
    naive = BinarySolution(np.zeros(domain.n_sets, dtype=bool))
    domain._cover_greedily(naive)
    greedy_cost = float(domain.costs[naive.bits].sum())
    greedy_sets = int(naive.cardinality)
    domain._strip_redundant(naive)
    stripped_cost = float(domain.costs[naive.bits].sum())
    stripped_sets = int(naive.cardinality)

    section("Constructive start, in two phases")
    facts([
        ("greedy cover (Chvatal)", f"cost {greedy_cost:,.0f} using {greedy_sets} sets"),
        ("after stripping redundant sets", f"cost {stripped_cost:,.0f} using {stripped_sets} sets"),
        ("recovered by phase two", f"{greedy_cost - stripped_cost:,.0f} "
                                   f"({100 * (greedy_cost - stripped_cost) / max(greedy_cost, 1):.1f}%)"),
    ])

    results = compare(build)
    report(results, note="Every operator here is followed by a repair that restores coverage, so the "
                         "search never leaves the feasible region. That is the opposite choice from "
                         "the routing domains, where infeasibility is penalised rather than forbidden.")

    growth = scaling_probe("setcover", sizes=(100, 400, 1000))
    report_scaling(growth)

    solved, result = best_solution(build, "uphh")
    bits = result.solution.bits
    chosen = np.flatnonzero(bits)
    uncovered = solved.uncovered(result.solution)
    section("Best cover found")
    print(f"  sets chosen: {len(chosen)} of {solved.n_sets}  ->  {', '.join(str(int(s)) for s in chosen)}")
    print(f"  total cost {result.best_reported:,.0f}")
    print(f"  elements covered: {solved.n_elements - int(uncovered.sum())} / {solved.n_elements}")

    checks([
        ("every element is covered", not bool(uncovered.any())),
        ("cost matches the sum of chosen set costs",
         abs(float(solved.costs[bits].sum()) - result.best_reported) < 1e-6),
        ("no chosen set is redundant",
         all(solved.uncovered(BinarySolution(np.where(np.arange(solved.n_sets) == s, False, bits))).any()
             for s in chosen)),
        ("every run returned a full cover", bool(results["feasible"].all())),
        ("search improved on the greedy construction", bool(results["best"].min() <= stripped_cost)),
    ])
    save("demo_09_setcover", results)


if __name__ == "__main__":
    main()
