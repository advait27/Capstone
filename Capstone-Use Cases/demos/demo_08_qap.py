"""Use case 8: Quadratic Assignment Problem.

Assign n facilities to n locations, minimising the sum over every pair of
(flow between the facilities) times (distance between their locations). A
classic hard case: the landscape is famously rugged, and instances above roughly
n = 50 have stayed open for decades.

The QAP is also the clearest illustration of why incremental evaluation is not
an optimisation detail but a precondition. Recomputing the objective from
scratch is O(n^2); the swap delta is O(n). That factor of n is the difference
between a search that explores and one that crawls.

Sample data: `data/qap_demo.dat`, 12 facilities in QAPLIB format.

Run:  python demos/demo_08_qap.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.core.rng import Rng
from colimits.instances.loaders import load_qaplib

INSTANCE = DATA / "qap_demo.dat"


def build():
    return load_qaplib(INSTANCE)


def main() -> None:
    banner("08", "QUADRATIC ASSIGNMENT",
           "minimise flow times distance over all pairs  ·  encoding: permutation")

    domain = build()
    domain.attach_heuristics()

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (QAPLIB)"),
        ("facilities / locations", domain.size),
        ("flow matrix", f"symmetric, mean {domain.flow.mean():.1f}"),
        ("distance matrix", f"Manhattan on a grid, mean {domain.distance.mean():.1f}"),
        ("search space", f"{domain.size}! assignments"),
        ("neighbourhood", "pairwise swap; 2-opt and Or-opt are meaningless here, so they are not offered"),
    ])

    # Show the cost of the delta, since it is the reason the QAP is tractable at all.
    rng = Rng(1)
    domain.set_memory_size(2)
    domain.initialise_solution(0, rng)
    sol = domain.get_solution(0)
    t0 = time.perf_counter()
    for _ in range(300):
        domain.evaluate(sol)
    full = (time.perf_counter() - t0) / 300
    t0 = time.perf_counter()
    for _ in range(300):
        domain.delta_swap(sol, 0, 1)
    delta = (time.perf_counter() - t0) / 300
    section("Why incremental evaluation matters here")
    facts([
        ("full evaluation", f"{full * 1e6:,.1f} microseconds   O(n^2)"),
        ("swap delta", f"{delta * 1e6:,.1f} microseconds   O(n)"),
        ("speed-up", f"{full / delta:,.1f}x at n={domain.size}, and it grows with n"),
    ])

    results = compare(build)
    report(results, note="Ruggedness is the QAP's defining feature: fitness-distance correlation is "
                         "very low, so a good solution tells you little about where the next one is. "
                         "That is why restart behaviour matters more here than neighbourhood design.")

    growth = scaling_probe("qap", sizes=(20, 60, 150))
    report_scaling(growth)

    solved, result = best_solution(build, "uphh")
    perm = result.solution.perm
    section("Best assignment found")
    print("  facility -> location")
    print("  " + "  ".join(f"{f}->{int(l)}" for f, l in enumerate(perm)))
    print(f"  cost {result.best_reported:,.0f}")

    recomputed = float((solved.flow * solved.distance[np.ix_(perm, perm)]).sum())
    checks([
        ("assignment is a permutation", sorted(perm.tolist()) == list(range(solved.size))),
        ("reported cost matches an independent recomputation",
         abs(recomputed - result.best_reported) < 1e-6),
        ("every run returned a feasible assignment", bool(results["feasible"].all())),
        ("search improved on a random assignment",
         bool(results["best"].min() < domain.get_objective(0))),
    ])
    save("demo_08_qap", results)


if __name__ == "__main__":
    main()
