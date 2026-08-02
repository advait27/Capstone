"""Seeded synthetic instance generators.

Public benchmark libraries are the gold standard for comparability, but they are
sparse and irregular in size: TSPLIB jumps from 200 cities to 442 to 1002, which
makes it impossible to trace a clean scaling curve. Since locating the point at
which each algorithm breaks down is the entire research question, the study needs
instances at controlled sizes, in controlled families, generated reproducibly.

So both are used. Generated instances give dense, even coverage of the size axis
and of structural parameters like clustering or capacity tightness. Library
instances anchor the results to published best-known values so that the absolute
quality of the implementations can be verified rather than assumed.

Every generator takes an explicit seed and returns a fully constructed domain.
"""

from __future__ import annotations

import numpy as np

from ..core.rng import Rng
from ..problems.assignment import MaxCutDomain, QAPDomain, SetCoverDomain
from ..problems.packing import BinPackingDomain, KnapsackDomain
from ..problems.routing import CVRPDomain, TSPDomain, VRPTWDomain
from ..problems.scheduling import JSSPDomain, PFSPDomain

__all__ = [
    "gen_tsp",
    "gen_cvrp",
    "gen_vrptw",
    "gen_pfsp",
    "gen_jssp",
    "gen_knapsack",
    "gen_binpacking",
    "gen_qap",
    "gen_setcover",
    "gen_maxcut",
    "GENERATORS",
]


def _points(rng: Rng, n: int, structure: str) -> np.ndarray:
    """Uniform or clustered points in a 1000x1000 square.

    Structure is a first-class parameter because clustering changes the search
    landscape far more than size does for routing problems: clustered instances
    have strong, easily discovered local structure and then a hard global
    assembly problem, which is a different failure mode from the uniform case.
    """
    if structure == "clustered":
        n_clusters = max(2, int(np.sqrt(n) / 2))
        centres = rng.generator.uniform(0, 1000, size=(n_clusters, 2))
        which = rng.generator.integers(0, n_clusters, size=n)
        spread = 1000.0 / (3 * n_clusters)
        pts = centres[which] + rng.generator.normal(0, spread, size=(n, 2))
        return np.clip(pts, 0, 1000)
    return rng.generator.uniform(0, 1000, size=(n, 2))


# ----------------------------------------------------------------------
# routing
# ----------------------------------------------------------------------


def gen_tsp(n: int, seed: int, structure: str = "uniform") -> TSPDomain:
    rng = Rng(seed)
    coords = _points(rng, n, structure)
    return TSPDomain(f"tsp-{structure}-n{n}-s{seed}", coords)


def gen_cvrp(
    n: int,
    seed: int,
    structure: str = "uniform",
    tightness: float = 0.85,
) -> CVRPDomain:
    """``tightness`` is the mean bin-fill implied by the capacity.

    At 0.95 the capacity binds hard and feasibility dominates the search; at 0.6
    it is nearly a multi-tour TSP. Sweeping this parameter separates "large" from
    "constrained", which are routinely conflated in benchmark results.
    """
    rng = Rng(seed)
    coords = _points(rng, n + 1, structure)
    demand = np.zeros(n + 1)
    demand[1:] = rng.generator.integers(1, 30, size=n)
    total = demand.sum()
    n_vehicles = max(2, int(np.ceil(n / 12)))
    capacity = float(np.ceil(total / (n_vehicles * tightness)))
    return CVRPDomain(
        f"cvrp-{structure}-n{n}-t{tightness}-s{seed}",
        coords,
        demand,
        capacity,
        n_vehicles=None,
    )


def gen_vrptw(n: int, seed: int, structure: str = "uniform", width: float = 0.2) -> VRPTWDomain:
    """``width`` is the time-window width as a fraction of the horizon."""
    rng = Rng(seed)
    coords = _points(rng, n + 1, structure)
    demand = np.zeros(n + 1)
    demand[1:] = rng.generator.integers(1, 30, size=n)
    n_vehicles = max(2, int(np.ceil(n / 12)))
    capacity = float(np.ceil(demand.sum() / (n_vehicles * 0.85)))

    horizon = 2000.0
    service = np.full(n + 1, 10.0)
    service[0] = 0.0
    centre = rng.generator.uniform(0.1 * horizon, 0.85 * horizon, size=n + 1)
    half = width * horizon / 2.0
    ready = np.maximum(0.0, centre - half)
    due = np.minimum(horizon, centre + half)
    ready[0], due[0] = 0.0, horizon
    return VRPTWDomain(
        f"vrptw-{structure}-n{n}-w{width}-s{seed}",
        coords,
        demand,
        capacity,
        ready,
        due,
        service,
    )


# ----------------------------------------------------------------------
# scheduling
# ----------------------------------------------------------------------


def gen_pfsp(n: int, seed: int, machines: int = 10) -> PFSPDomain:
    rng = Rng(seed)
    times = rng.generator.integers(1, 100, size=(n, machines)).astype(np.float64)
    return PFSPDomain(f"pfsp-n{n}-m{machines}-s{seed}", times)


def gen_jssp(n: int, seed: int, machines: int | None = None) -> JSSPDomain:
    """Square job shop by default (jobs = machines), as in the Taillard family."""
    rng = Rng(seed)
    m = machines or max(2, min(n, int(np.sqrt(n * 2)) or 2))
    m = max(2, m)
    order = np.stack([rng.permutation(m) for _ in range(n)]).astype(np.int32)
    durations = rng.generator.integers(1, 100, size=(n, m)).astype(np.float64)
    return JSSPDomain(f"jssp-n{n}-m{m}-s{seed}", order, durations)


# ----------------------------------------------------------------------
# packing
# ----------------------------------------------------------------------


def gen_knapsack(n: int, seed: int, correlation: str = "weak", ratio: float = 0.5) -> KnapsackDomain:
    """``correlation`` controls how hard the instance really is.

    Uncorrelated knapsacks are trivial for greedy density ordering. Strongly
    correlated ones (value = weight + constant) defeat it completely and are the
    standard hard family in the literature. Including all three makes the point
    that instance *structure*, not instance size, is what actually determines
    where a knapsack heuristic fails.
    """
    rng = Rng(seed)
    weights = rng.generator.integers(1, 1000, size=n).astype(np.float64)
    if correlation == "uncorrelated":
        values = rng.generator.integers(1, 1000, size=n).astype(np.float64)
    elif correlation == "strong":
        values = weights + 100.0
    else:  # weak
        values = np.maximum(1.0, weights + rng.generator.integers(-100, 100, size=n))
    capacity = float(np.floor(ratio * weights.sum()))
    return KnapsackDomain(f"knap-{correlation}-n{n}-r{ratio}-s{seed}", weights, values, capacity)


def gen_binpacking(n: int, seed: int, family: str = "uniform") -> BinPackingDomain:
    """``triplet`` instances have a known optimum: exactly n/3 bins, perfectly full.

    That makes them the single most useful diagnostic in the study, because any
    gap observed on a triplet instance is unambiguously the algorithm's fault.
    """
    rng = Rng(seed)
    capacity = 1000.0
    if family == "triplet":
        n = 3 * max(1, n // 3)
        big = rng.generator.uniform(380, 490, size=n // 3)
        mid = rng.generator.uniform(250, 310, size=n // 3)
        small = capacity - big - mid
        sizes = np.concatenate([big, mid, small])
        rng.shuffle(sizes)
        return BinPackingDomain(f"bpp-triplet-n{n}-s{seed}", sizes, capacity, best_known=n // 3)
    if family == "hard":
        sizes = rng.generator.uniform(0.25 * capacity, 0.5 * capacity, size=n)
    else:
        sizes = rng.generator.uniform(0.05 * capacity, 0.7 * capacity, size=n)
    return BinPackingDomain(f"bpp-{family}-n{n}-s{seed}", sizes, capacity)


# ----------------------------------------------------------------------
# assignment and covering
# ----------------------------------------------------------------------


def gen_qap(n: int, seed: int, structure: str = "random") -> QAPDomain:
    """``grid`` instances place facilities on a lattice, as in the nug/tai families."""
    rng = Rng(seed)
    flow = rng.generator.integers(0, 100, size=(n, n)).astype(np.float64)
    flow = np.triu(flow, 1)
    flow = flow + flow.T
    if structure == "grid":
        side = int(np.ceil(np.sqrt(n)))
        pts = np.array([[i % side, i // side] for i in range(n)], dtype=np.float64)
        dist = np.abs(pts[:, None, :] - pts[None, :, :]).sum(axis=2)
    else:
        pts = rng.generator.uniform(0, 100, size=(n, 2))
        dx = pts[:, None, :] - pts[None, :, :]
        dist = np.sqrt((dx**2).sum(axis=2))
    return QAPDomain(f"qap-{structure}-n{n}-s{seed}", flow, dist)


def gen_setcover(
    n: int,
    seed: int,
    n_sets: int | None = None,
    density: float = 0.05,
) -> SetCoverDomain:
    """``n`` is the number of elements to cover; ``n_sets`` defaults to ``2n``."""
    n_elements = int(n)
    rng = Rng(seed)
    n_sets = n_sets or max(10, n_elements * 2)
    coverage = rng.generator.random((n_elements, n_sets)) < density
    # Guarantee feasibility: every element is covered by at least one set.
    for e in range(n_elements):
        if not coverage[e].any():
            coverage[e, rng.randint(0, n_sets)] = True
    # Guarantee usefulness: no empty sets.
    for s in range(n_sets):
        if not coverage[:, s].any():
            coverage[rng.randint(0, n_elements), s] = True
    costs = rng.generator.integers(1, 100, size=n_sets).astype(np.float64)
    return SetCoverDomain(f"scp-e{n_elements}-s{n_sets}-d{density}-seed{seed}", coverage, costs)


def gen_maxcut(n: int, seed: int, degree: int = 6, weighted: bool = True) -> MaxCutDomain:
    """Random regular-ish sparse graph, mirroring the G-set family."""
    rng = Rng(seed)
    edge_set: set[tuple[int, int]] = set()
    target = n * degree // 2
    attempts = 0
    while len(edge_set) < target and attempts < target * 20:
        a, b = rng.two_distinct(n)
        edge_set.add((min(a, b), max(a, b)))
        attempts += 1
    edges = np.array(sorted(edge_set), dtype=np.int32)
    if weighted:
        weights = rng.generator.choice([-1.0, 1.0], size=edges.shape[0])
    else:
        weights = np.ones(edges.shape[0], dtype=np.float64)
    return MaxCutDomain(f"maxcut-n{n}-d{degree}-s{seed}", n, edges, weights)


GENERATORS = {
    "tsp": gen_tsp,
    "cvrp": gen_cvrp,
    "vrptw": gen_vrptw,
    "pfsp": gen_pfsp,
    "jssp": gen_jssp,
    "knapsack": gen_knapsack,
    "binpacking": gen_binpacking,
    "qap": gen_qap,
    "setcover": gen_setcover,
    "maxcut": gen_maxcut,
}
