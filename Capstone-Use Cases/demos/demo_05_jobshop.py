"""Use case 5: Job Shop Scheduling.

Every job has its own machine order. Minimise the makespan. Unlike the flow
shop, a permutation here is only a *priority list*: decoding resolves machine
conflicts, and many different orderings decode to the same schedule. Those large
neutral plateaus are what make the job shop hard for any local search that only
accepts strict improvements.

Sample data: `data/jssp_demo.txt`, 6 jobs on 6 machines.

Run:  python demos/demo_05_jobshop.py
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
from colimits.instances.loaders import load_taillard_jssp

INSTANCE = DATA / "jssp_demo.txt"


def build():
    return load_taillard_jssp(INSTANCE)


def decode(domain, chrom):
    """Replay the priority list into a schedule and report per-machine finish times."""
    job_next = np.zeros(domain.n_jobs, dtype=int)
    job_free = np.zeros(domain.n_jobs)
    machine_free = np.zeros(domain.n_machines)
    for j in chrom:
        j = int(j)
        op = job_next[j]
        m = int(domain.machines[j, op])
        start = max(job_free[j], machine_free[m])
        end = start + float(domain.durations[j, op])
        job_free[j] = machine_free[m] = end
        job_next[j] += 1
    return machine_free


def main() -> None:
    banner("05", "JOB SHOP SCHEDULING",
           "minimise makespan with per-job machine routes  ·  encoding: permutation with repetition")

    domain = build()
    domain.attach_heuristics()
    bound, bound_kind = lower_bound(domain)

    section("Instance")
    facts([
        ("file", f"data/{INSTANCE.name}"),
        ("jobs x machines", f"{domain.n_jobs} x {domain.n_machines}"),
        ("operations", domain.size),
        ("encoding", "each job repeated once per machine; every ordering decodes to a valid schedule"),
        ("lower bound", f"{bound:,.0f}   [{bound_kind}]"),
    ])

    rng = Rng(1)
    domain.set_memory_size(2)
    mwr = domain.initialise_solution(0, rng, greedy=True)
    section("Constructive start")
    facts([("most-work-remaining dispatch", f"{mwr:,.0f}")])

    results = compare(build)
    report(results, note="The job shop is where accepting sideways moves earns its keep. Many "
                         "distinct priority lists decode to the same makespan, so a search that only "
                         "accepts strict improvement sits on a plateau until the budget runs out.")

    growth = scaling_probe("jssp", sizes=(8, 15, 25), solvers=("ils", "sa", "alns", "uphh"), machines=10)
    report_scaling(growth)

    solved, result = best_solution(build, "uphh")
    finishes = decode(solved, result.solution.perm)
    section("Best schedule found")
    print(f"  makespan {result.best_reported:,.0f}   "
          f"({100 * (result.best_reported - bound) / bound:.1f}% above the lower bound)")
    for m, f in enumerate(finishes):
        bar = "#" * int(40 * f / max(finishes))
        print(f"    machine {m}: finishes {f:>7.0f}  {bar}")

    counts = np.bincount(result.solution.perm, minlength=solved.n_jobs)
    checks([
        ("chromosome contains each job exactly once per machine",
         bool(np.all(counts == solved.n_ops))),
        ("decoded makespan matches the reported objective",
         abs(float(max(finishes)) - result.best_reported) < 1e-6),
        ("makespan is at or above the valid lower bound", result.best_reported >= bound - 1e-6),
        ("every run returned a feasible schedule", bool(results["feasible"].all())),
    ])
    save("demo_05_jobshop", results)


if __name__ == "__main__":
    main()
