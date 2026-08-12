"""Use case 3: Vehicle Routing with Time Windows.

The CVRP plus a window on every customer: arrive too early and the vehicle
waits, arrive too late and the visit is infeasible. Time windows break the
symmetry that routing local search leans on, because reversing a route segment
no longer leaves its cost unchanged.

Sample data: `data/vrptw_demo.txt`, 15 customers in Solomon format.

Run:  python demos/demo_03_vrptw.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (DATA, banner, best_solution, checks, compare, facts, report,
                     report_scaling, save, scaling_probe, section)
from colimits.instances.loaders import load_solomon

INSTANCE = DATA / "vrptw_demo.txt"


def build():
    return load_solomon(INSTANCE)


def route_schedule(domain, route):
    """Walk one route and return (arrival, start, lateness) per customer.

    Written out explicitly rather than reusing the objective, because the point
    of the demo is to show that the schedule really does respect the windows,
    and reusing the same code that produced the number would prove nothing.
    """
    t, prev, out = 0.0, 0, []
    for c in route:
        t += domain.dist.d(prev, c)
        arrival = t
        if t < domain.ready[c]:
            t = float(domain.ready[c])
        lateness = max(0.0, t - float(domain.due[c]))
        out.append((c, arrival, t, lateness))
        t += float(domain.service[c])
        prev = c
    return out


def main() -> None:
    banner("03", "VEHICLE ROUTING WITH TIME WINDOWS",
           "capacity plus hard-in-principle time windows  ·  encoding: route set")

    domain = build()
    domain.attach_heuristics()
    widths = (domain.due[1:] - domain.ready[1:])

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}  (Solomon)"),
        ("customers", domain.size),
        ("vehicle capacity", f"{domain.capacity:,.0f}"),
        ("planning horizon", f"{float(domain.due[0]):,.0f}"),
        ("mean window width", f"{widths.mean():,.0f}  ({100 * widths.mean() / float(domain.due[0]):.0f}% of horizon)"),
        ("service time per stop", f"{float(domain.service[1]):,.0f}"),
    ])

    results = compare(build)
    report(results, note="Window violations are penalised inside the route cost rather than "
                         "forbidden. Letting the search pass through infeasible territory is standard "
                         "in the routing literature and it matters here: with a hard filter, most of "
                         "the ruin-and-recreate portfolio would be rejected outright on tight windows.")

    growth = scaling_probe("vrptw", sizes=(40, 120, 300))
    report_scaling(growth)

    solved, result = best_solution(build, "uphh", seconds=3.0)
    routes = [r for r in result.solution.routes if r]
    section(f"Best solution found: {len(routes)} routes, cost {result.best_reported:,.2f}")
    total_late, total_over = 0.0, 0
    for i, route in enumerate(routes, 1):
        load = float(solved.demand[np.asarray(route)].sum())
        sched = route_schedule(solved, route)
        late = sum(l for _, _, _, l in sched)
        total_late += late
        if load > solved.capacity + 1e-9:
            total_over += 1
        print(f"  route {i}: load {load:>5.0f}/{solved.capacity:<5.0f} lateness {late:>6.1f}")
        for c, arrival, start, l in sched:
            mark = "  LATE" if l > 1e-9 else ""
            print(f"      cust {c:>3}  arrive {arrival:>7.1f}  start {start:>7.1f}  "
                  f"window [{float(solved.ready[c]):>6.1f}, {float(solved.due[c]):>6.1f}]{mark}")

    served = sorted(result.solution.customers())
    checks([
        ("every customer served exactly once", served == list(range(1, solved.size + 1))),
        ("no route exceeds vehicle capacity", total_over == 0),
        ("no customer is served after its due time", total_late <= 1e-6),
        ("every run returned a feasible solution", bool(results["feasible"].all())),
    ])
    save("demo_03_vrptw", results)


if __name__ == "__main__":
    main()
