"""Generate the demo instances, in the real benchmark file formats.

The instances are committed, so the demos run without this script. It exists so
that the sample data is reproducible rather than mysterious, and so anyone can
regenerate it at a different size by changing one number.

Two deliberate choices:

**Real formats, not a convenient internal one.** Each file is written in the
format its community actually uses: TSPLIB for the TSP, CVRPLIB for the CVRP,
Solomon for the VRPTW, Taillard for the shops, QAPLIB for the QAP, OR-Library
for set cover, G-set for max-cut, Falkenauer for bin packing. The demos
therefore exercise the loaders, not just the solvers, and swapping in a real
downloaded instance is a one-line change.

**Small enough to inspect, hard enough to separate algorithms.** Every instance
fits on a screen. Two of them (knapsack and the triplet bin packing) carry a
provable optimum, which is what lets the demos assert correctness rather than
merely report numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ----------------------------------------------------------------------
# routing
# ----------------------------------------------------------------------


def write_tsp(n: int = 20, seed: int = 1) -> Path:
    rng = _rng(seed)
    coords = rng.integers(0, 100, size=(n, 2))
    lines = [
        "NAME : demo20",
        "COMMENT : Demo instance for the colimits capstone (generated, TSPLIB EUC_2D format)",
        "TYPE : TSP",
        f"DIMENSION : {n}",
        "EDGE_WEIGHT_TYPE : EUC_2D",
        "NODE_COORD_SECTION",
    ]
    lines += [f"{i + 1} {int(x)} {int(y)}" for i, (x, y) in enumerate(coords)]
    lines.append("EOF")
    path = HERE / "tsp_demo.tsp"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_cvrp(n_customers: int = 16, seed: int = 2) -> Path:
    rng = _rng(seed)
    coords = rng.integers(0, 100, size=(n_customers + 1, 2))
    coords[0] = [50, 50]  # depot in the middle
    demand = np.zeros(n_customers + 1, dtype=int)
    demand[1:] = rng.integers(3, 20, size=n_customers)
    # Capacity chosen so that roughly four vehicles are needed: tight enough
    # that the assignment decision matters, loose enough to stay feasible.
    capacity = int(np.ceil(demand.sum() / 4))

    lines = [
        "NAME : demo-cvrp16",
        "COMMENT : Demo instance for the colimits capstone (generated, CVRPLIB format)",
        "TYPE : CVRP",
        f"DIMENSION : {n_customers + 1}",
        "EDGE_WEIGHT_TYPE : EUC_2D",
        f"CAPACITY : {capacity}",
        "NODE_COORD_SECTION",
    ]
    lines += [f"{i + 1} {int(x)} {int(y)}" for i, (x, y) in enumerate(coords)]
    lines.append("DEMAND_SECTION")
    lines += [f"{i + 1} {int(d)}" for i, d in enumerate(demand)]
    lines += ["DEPOT_SECTION", "1", "-1", "EOF"]
    path = HERE / "cvrp_demo.vrp"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_vrptw(n_customers: int = 15, seed: int = 3) -> Path:
    rng = _rng(seed)
    coords = rng.integers(10, 90, size=(n_customers + 1, 2))
    coords[0] = [50, 50]
    demand = np.zeros(n_customers + 1, dtype=int)
    demand[1:] = rng.integers(5, 25, size=n_customers)
    capacity = int(np.ceil(demand.sum() / 3))

    horizon = 240
    ready = np.zeros(n_customers + 1, dtype=int)
    due = np.full(n_customers + 1, horizon, dtype=int)
    service = np.zeros(n_customers + 1, dtype=int)
    service[1:] = 10
    # Windows wide enough that a feasible solution exists, narrow enough that
    # the ordering decision has real consequences.
    centres = rng.integers(40, horizon - 40, size=n_customers)
    ready[1:] = np.maximum(0, centres - 35)
    due[1:] = np.minimum(horizon, centres + 35)

    lines = [
        "demo-vrptw15",
        "",
        "VEHICLE",
        "NUMBER     CAPACITY",
        f"  {n_customers}         {capacity}",
        "",
        "CUSTOMER",
        "CUST NO.  XCOORD.   YCOORD.    DEMAND   READY TIME  DUE DATE   SERVICE TIME",
        "",
    ]
    for i in range(n_customers + 1):
        lines.append(
            f"{i:>5}{int(coords[i][0]):>10}{int(coords[i][1]):>10}{int(demand[i]):>10}"
            f"{int(ready[i]):>12}{int(due[i]):>11}{int(service[i]):>14}"
        )
    path = HERE / "vrptw_demo.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------
# scheduling
# ----------------------------------------------------------------------


def write_pfsp(n_jobs: int = 12, n_machines: int = 5, seed: int = 4) -> Path:
    rng = _rng(seed)
    times = rng.integers(10, 99, size=(n_jobs, n_machines))
    lines = [
        "Demo permutation flow shop for the colimits capstone (Taillard layout)",
        "number of jobs, number of machines, initial seed, upper bound, lower bound",
        f"          {n_jobs}           {n_machines}      123456789        0        0",
        "processing times :",
    ]
    # Taillard stores the matrix machine-major: one row per machine.
    for m in range(n_machines):
        lines.append(" ".join(f"{int(times[j, m]):>4}" for j in range(n_jobs)))
    path = HERE / "pfsp_demo.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_jssp(n_jobs: int = 6, n_machines: int = 6, seed: int = 5) -> Path:
    rng = _rng(seed)
    lines = [
        "# Demo job shop for the colimits capstone",
        "# First line: jobs machines. Then one line per job: (machine, duration) pairs.",
        f"{n_jobs} {n_machines}",
    ]
    for _ in range(n_jobs):
        order = rng.permutation(n_machines)
        durations = rng.integers(5, 40, size=n_machines)
        lines.append(" ".join(f"{int(m):>3}{int(d):>4}" for m, d in zip(order, durations)))
    path = HERE / "jssp_demo.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------
# packing
# ----------------------------------------------------------------------


def write_knapsack(n: int = 30, seed: int = 6) -> Path:
    rng = _rng(seed)
    weights = rng.integers(10, 100, size=n)
    # Strongly correlated: value = weight + constant. This defeats the greedy
    # density rule, which is the whole point of choosing it for a demo.
    values = weights + 20
    capacity = int(weights.sum() // 2)
    lines = [
        "# Demo 0/1 knapsack for the colimits capstone (strongly correlated family)",
        "# First line: n capacity. Then one 'value weight' pair per line.",
        f"{n} {capacity}",
    ]
    lines += [f"{int(v):>5} {int(w):>5}" for v, w in zip(values, weights)]
    path = HERE / "knapsack_demo.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_binpacking(n_triplets: int = 8, seed: int = 7) -> Path:
    """Falkenauer triplet instance: the optimum is exactly ``n_triplets`` bins.

    Every item belongs to a triple that sums to the capacity exactly, so a
    perfect packing exists and uses one bin per triple. Nothing can do better,
    which turns the demo's reported gap into a true gap rather than a guess.
    """
    rng = _rng(seed)
    capacity = 1000
    big = rng.integers(380, 490, size=n_triplets)
    mid = rng.integers(250, min(310, capacity - 380 - 100), size=n_triplets)
    small = capacity - big - mid
    sizes = np.concatenate([big, mid, small])
    rng.shuffle(sizes)
    assert sizes.min() > 0 and sizes.sum() == capacity * n_triplets

    lines = [f"{len(sizes)}", f"{capacity}"] + [str(int(s)) for s in sizes]
    path = HERE / "binpacking_demo.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


# ----------------------------------------------------------------------
# assignment and covering
# ----------------------------------------------------------------------


def write_qap(n: int = 12, seed: int = 8) -> Path:
    rng = _rng(seed)
    flow = rng.integers(0, 20, size=(n, n))
    flow = np.triu(flow, 1)
    flow = flow + flow.T
    pts = rng.integers(0, 30, size=(n, 2))
    dist = np.abs(pts[:, None, :] - pts[None, :, :]).sum(axis=2)  # Manhattan, grid layout

    lines = [f"{n}", ""]
    for row in flow:
        lines.append(" ".join(f"{int(v):>3}" for v in row))
    lines.append("")
    for row in dist:
        lines.append(" ".join(f"{int(v):>3}" for v in row))
    path = HERE / "qap_demo.dat"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_setcover(n_elements: int = 30, n_sets: int = 60, seed: int = 9) -> Path:
    rng = _rng(seed)
    coverage = rng.random((n_elements, n_sets)) < 0.12
    for e in range(n_elements):  # every element must be coverable
        if not coverage[e].any():
            coverage[e, rng.integers(0, n_sets)] = True
    for s in range(n_sets):  # no empty sets
        if not coverage[:, s].any():
            coverage[rng.integers(0, n_elements), s] = True
    costs = rng.integers(1, 40, size=n_sets)

    lines = [f" {n_elements} {n_sets}"]
    # OR-Library writes costs in rows of twelve.
    for i in range(0, n_sets, 12):
        lines.append(" " + " ".join(f"{int(c):>3}" for c in costs[i : i + 12]))
    for e in range(n_elements):
        cols = np.flatnonzero(coverage[e]) + 1  # OR-Library is 1-based
        lines.append(f" {len(cols)}")
        for i in range(0, len(cols), 12):
            lines.append(" " + " ".join(f"{int(c):>3}" for c in cols[i : i + 12]))
    path = HERE / "setcover_demo.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def write_maxcut(n: int = 25, degree: int = 5, seed: int = 10) -> Path:
    rng = _rng(seed)
    edges = set()
    target = n * degree // 2
    while len(edges) < target:
        a, b = rng.integers(0, n, size=2)
        if a != b:
            edges.add((min(int(a), int(b)), max(int(a), int(b))))
    edges = sorted(edges)
    weights = rng.choice([-1, 1], size=len(edges))

    lines = [f"{n} {len(edges)}"]
    lines += [f"{u + 1} {v + 1} {int(w)}" for (u, v), w in zip(edges, weights)]
    path = HERE / "maxcut_demo.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


WRITERS = [
    write_tsp, write_cvrp, write_vrptw, write_pfsp, write_jssp,
    write_knapsack, write_binpacking, write_qap, write_setcover, write_maxcut,
]


def main() -> None:
    for writer in WRITERS:
        path = writer()
        print(f"wrote {path.name:<22} {path.stat().st_size:>6} bytes")


if __name__ == "__main__":
    main()
