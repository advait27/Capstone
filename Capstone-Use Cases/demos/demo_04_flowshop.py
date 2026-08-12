"""Use case 4: Permutation Flow Shop Scheduling.

Every job visits every machine in the same order. Choose the job sequence that
minimises the makespan, the time the last job leaves the last machine. A
permutation *is* the solution here: every ordering is feasible, and decoding is a
simple recursion.

Sample data: `data/pfsp_demo.txt`, 12 jobs on 5 machines in Taillard layout.

Run:  python demos/demo_04_flowshop.py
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
from colimits.instances.loaders import load_taillard_pfsp

INSTANCE = DATA / "pfsp_demo.txt"


def build():
    return load_taillard_pfsp(INSTANCE)


def main() -> None:
    banner("04", "PERMUTATION FLOW SHOP",
           "minimise makespan over a shared machine order  ·  encoding: permutation")

    domain = build()
    domain.attach_heuristics()
    bound, bound_kind = lower_bound(domain)

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (Taillard layout)"),
        ("jobs", domain.n_jobs),
        ("machines", domain.n_machines),
        ("total work", f"{domain.times.sum():,.0f}"),
        ("busiest machine load", f"{domain.times.sum(axis=0).max():,.0f}"),
        ("longest job", f"{domain.times.sum(axis=1).max():,.0f}"),
        ("lower bound", f"{bound:,.0f}   [{bound_kind}]"),
    ])

    rng = Rng(1)
    domain.set_memory_size(2)
    neh = domain.initialise_solution(0, rng, greedy=True)
    random_start = domain.initialise_solution(1, rng, greedy=False)
    section("Constructive start")
    facts([
        ("random sequence", f"{random_start:,.0f}"),
        ("NEH construction", f"{neh:,.0f}   (still the reference constructive heuristic for the PFSP)"),
    ])

    # Iterated greedy is the reigning method for this problem, so it belongs in
    # the panel: without it the flow-shop column would be a straw man.
    results = compare(build, solvers=("hillclimb", "sa", "ils", "ig", "alns", "uphh"))
    report(results, note="Iterated greedy (ig) is included because it is the reference method for "
                         "this problem specifically. On a 12-job instance the whole panel reaches the "
                         "same answer, which is the honest result at this size.")

    growth = scaling_probe("pfsp", sizes=(20, 100, 300), solvers=("ils", "ig", "alns", "uphh"), machines=10)
    report_scaling(growth)

    solved, result = best_solution(build, "uphh")
    order = result.solution.perm
    section("Best schedule found")
    print("  job order: " + " -> ".join(str(int(j)) for j in order))
    print(f"  makespan {result.best_reported:,.0f}   "
          f"({100 * (result.best_reported - bound) / bound:.1f}% above the lower bound)")

    checks([
        ("sequence is a permutation of all jobs",
         sorted(order.tolist()) == list(range(solved.n_jobs))),
        ("makespan is at or above the valid lower bound", result.best_reported >= bound - 1e-6),
        ("no solver beat the lower bound", bool(results["best"].min() >= bound - 1e-6)),
        ("every run returned a feasible schedule", bool(results["feasible"].all())),
        ("search matched or improved on NEH", bool(results["best"].min() <= neh)),
    ])
    save("demo_04_flowshop", results)


if __name__ == "__main__":
    main()
