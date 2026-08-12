"""Use case 2: Capacitated Vehicle Routing Problem.

Serve every customer from a single depot using vehicles of fixed capacity, at
minimum total distance. Adds two decisions the TSP does not have: how many
vehicles to use, and which customers share one.

Sample data: `data/cvrp_demo.vrp`, 16 customers in CVRPLIB format.

Run:  python demos/demo_02_cvrp.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.core.rng import Rng
from colimits.instances.loaders import load_cvrplib

INSTANCE = DATA / "cvrp_demo.vrp"


def build():
    return load_cvrplib(INSTANCE)


def main() -> None:
    banner("02", "CAPACITATED VEHICLE ROUTING",
           "minimise distance subject to vehicle capacity  ·  encoding: route set")

    domain = build()
    domain.attach_heuristics()
    total_demand = float(domain.demand[1:].sum())
    min_vehicles = int(np.ceil(total_demand / domain.capacity))

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (CVRPLIB)"),
        ("customers", domain.size),
        ("vehicle capacity", f"{domain.capacity:,.0f}"),
        ("total demand", f"{total_demand:,.0f}"),
        ("vehicles needed (lower bound)", min_vehicles),
        ("encoding", domain.encoding.value),
    ])

    rng = Rng(1)
    domain.set_memory_size(2)
    savings = domain.initialise_solution(0, rng, greedy=True)
    section("Constructive start")
    facts([("Clarke-Wright savings", f"{savings:,.1f}")])

    results = compare(build)
    report(results, note="Capacity turns routing into a two-level decision: which customers travel "
                         "together, then in what order. Ruin-and-recreate operators matter far more "
                         "here than on the TSP because they can move a whole cluster between vehicles.")

    growth = scaling_probe("cvrp", sizes=(50, 150, 400))
    report_scaling(growth, note="Routing evaluations get expensive quickly. At n=400 a solver "
                                "completes only a few dozen iterations in this budget, which is a "
                                "limit of a different kind from running out of search quality.")

    solved, result = best_solution(build, "uphh")
    routes = [r for r in result.solution.routes if r]
    section(f"Best solution found: {len(routes)} routes, distance {result.best_reported:,.2f}")
    overloaded = 0
    for i, route in enumerate(routes, 1):
        load = float(solved.demand[np.asarray(route)].sum())
        flag = "" if load <= solved.capacity + 1e-9 else "  <-- OVER CAPACITY"
        if flag:
            overloaded += 1
        print(f"  route {i}: load {load:>5.0f} / {solved.capacity:>5.0f}   "
              f"depot -> {' -> '.join(str(c) for c in route)} -> depot{flag}")

    served = sorted(result.solution.customers())
    checks([
        ("every customer served exactly once", served == list(range(1, solved.size + 1))),
        ("no route exceeds vehicle capacity", overloaded == 0),
        ("vehicle count at or above the demand lower bound", len(routes) >= min_vehicles),
        ("every run returned a feasible solution", bool(results["feasible"].all())),
        ("search improved on the savings construction", bool(results["best"].min() <= savings)),
    ])
    save("demo_02_cvrp", results)


if __name__ == "__main__":
    main()
