"""Parsers for the standard public benchmark formats.

Generated instances give clean scaling curves; library instances give
credibility. A gap of 2.1 percent on a random 500-city instance means nothing to
a reader, because nobody knows what the optimum is. A gap of 2.1 percent on
``pr1002``, whose optimum has been known since 1994, is a statement anyone can
check.

Supported formats, all read from plain text so no third-party parser is needed:

=================  ==========================================================
TSPLIB ``.tsp``    EUC_2D node coordinates (the TSP benchmark standard)
CVRPLIB ``.vrp``   TSPLIB dialect with DEMAND_SECTION and CAPACITY
Solomon ``.txt``   VRPTW with time windows and service times
Taillard           Flow shop and job shop instance blocks
QAPLIB ``.dat``    Flow and distance matrices
OR-Library ``scp`` Set covering, column-oriented
G-set              Max-cut edge lists
=================  ==========================================================

Every loader returns a fully constructed domain, so a library instance and a
generated one are interchangeable everywhere downstream.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..problems.assignment import MaxCutDomain, QAPDomain, SetCoverDomain
from ..problems.packing import BinPackingDomain, KnapsackDomain
from ..problems.routing import CVRPDomain, TSPDomain, VRPTWDomain
from ..problems.scheduling import JSSPDomain, PFSPDomain

__all__ = [
    "load_tsplib",
    "load_cvrplib",
    "load_solomon",
    "load_taillard_pfsp",
    "load_taillard_jssp",
    "load_qaplib",
    "load_orlib_scp",
    "load_gset",
    "load_binpacking_falkenauer",
    "load_knapsack",
    "load_any",
]


def _numbers(text: str) -> list[float]:
    return [float(t) for t in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", text)]


def _sections(text: str) -> dict[str, str]:
    """Split a TSPLIB-dialect file into its named sections."""
    keys = [
        "NODE_COORD_SECTION",
        "DEMAND_SECTION",
        "DEPOT_SECTION",
        "EDGE_WEIGHT_SECTION",
        "EOF",
    ]
    out: dict[str, str] = {}
    positions = [(text.find(k), k) for k in keys if text.find(k) >= 0]
    positions.sort()
    for idx, (pos, key) in enumerate(positions):
        end = positions[idx + 1][0] if idx + 1 < len(positions) else len(text)
        out[key] = text[pos + len(key) : end]
    return out


# ----------------------------------------------------------------------
# routing
# ----------------------------------------------------------------------


def load_tsplib(path: str | Path, best_known: float | None = None) -> TSPDomain:
    text = Path(path).read_text()
    secs = _sections(text)
    if "NODE_COORD_SECTION" not in secs:
        raise ValueError(f"{path}: only EUC_2D coordinate instances are supported")
    nums = _numbers(secs["NODE_COORD_SECTION"])
    triples = np.asarray(nums[: (len(nums) // 3) * 3]).reshape(-1, 3)
    coords = triples[:, 1:3]
    name = re.search(r"NAME\s*:\s*(\S+)", text)
    return TSPDomain(name.group(1) if name else Path(path).stem, coords, best_known)


def load_cvrplib(path: str | Path, best_known: float | None = None) -> CVRPDomain:
    text = Path(path).read_text()
    secs = _sections(text)
    cap_m = re.search(r"CAPACITY\s*:\s*(\d+)", text)
    if cap_m is None or "NODE_COORD_SECTION" not in secs:
        raise ValueError(f"{path}: not a recognisable CVRPLIB instance")
    capacity = float(cap_m.group(1))

    nums = _numbers(secs["NODE_COORD_SECTION"])
    coords = np.asarray(nums[: (len(nums) // 3) * 3]).reshape(-1, 3)[:, 1:3]
    dnums = _numbers(secs.get("DEMAND_SECTION", ""))
    demand = np.asarray(dnums[: (len(dnums) // 2) * 2]).reshape(-1, 2)[:, 1]

    name_m = re.search(r"NAME\s*:\s*(\S+)", text)
    veh_m = re.search(r"No of trucks\s*:\s*(\d+)", text) or re.search(r"VEHICLES\s*:\s*(\d+)", text)
    return CVRPDomain(
        name_m.group(1) if name_m else Path(path).stem,
        coords,
        demand,
        capacity,
        n_vehicles=int(veh_m.group(1)) if veh_m else None,
        best_known=best_known,
    )


def load_solomon(path: str | Path, best_known: float | None = None) -> VRPTWDomain:
    """Solomon VRPTW format: a vehicle block, then one row per customer."""
    lines = [ln.rstrip() for ln in Path(path).read_text().splitlines()]
    veh_idx = next(i for i, ln in enumerate(lines) if "NUMBER" in ln and "CAPACITY" in ln)
    n_vehicles, capacity = (int(v) for v in _numbers(lines[veh_idx + 1])[:2])
    cust_idx = next(i for i, ln in enumerate(lines) if "CUST" in ln.upper() and "NO." in ln.upper())

    rows = []
    for ln in lines[cust_idx + 1 :]:
        vals = _numbers(ln)
        if len(vals) >= 7:
            rows.append(vals[:7])
    data = np.asarray(rows, dtype=np.float64)
    coords = data[:, 1:3]
    demand = data[:, 3]
    ready, due, service = data[:, 4], data[:, 5], data[:, 6]
    return VRPTWDomain(
        Path(path).stem,
        coords,
        demand,
        float(capacity),
        ready,
        due,
        service,
        n_vehicles=int(n_vehicles),
        best_known=best_known,
    )


# ----------------------------------------------------------------------
# scheduling
# ----------------------------------------------------------------------


def load_taillard_pfsp(path: str | Path, index: int = 0, best_known: float | None = None) -> PFSPDomain:
    """Read the ``index``-th instance block from a Taillard flow-shop file."""
    text = Path(path).read_text()
    blocks = re.split(r"number of jobs.*\n", text, flags=re.IGNORECASE)[1:]
    if not blocks:
        nums = _numbers(text)
        n, m = int(nums[0]), int(nums[1])
        times = np.asarray(nums[2 : 2 + n * m]).reshape(n, m)
        return PFSPDomain(Path(path).stem, times, best_known)
    header = _numbers(blocks[index].splitlines()[0])
    n, m = int(header[0]), int(header[1])
    body = "\n".join(blocks[index].splitlines()[1:])
    body = re.split(r"processing times", body, flags=re.IGNORECASE)[-1]
    nums = _numbers(body)[: n * m]
    # Taillard stores the matrix machine-major; the domain wants job-major.
    times = np.asarray(nums).reshape(m, n).T
    return PFSPDomain(f"{Path(path).stem}-{index}", times, best_known)


def load_taillard_jssp(path: str | Path, index: int = 0, best_known: float | None = None) -> JSSPDomain:
    """Read a job-shop instance in the ``machine duration`` pair format."""
    text = Path(path).read_text()
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    header = _numbers(lines[0])
    n, m = int(header[0]), int(header[1])
    machines = np.zeros((n, m), dtype=np.int32)
    durations = np.zeros((n, m), dtype=np.float64)
    for j in range(n):
        vals = _numbers(lines[1 + j])
        for k in range(m):
            machines[j, k] = int(vals[2 * k])
            durations[j, k] = float(vals[2 * k + 1])
    return JSSPDomain(f"{Path(path).stem}-{index}", machines, durations, best_known)


# ----------------------------------------------------------------------
# assignment and covering
# ----------------------------------------------------------------------


def load_qaplib(path: str | Path, best_known: float | None = None) -> QAPDomain:
    nums = _numbers(Path(path).read_text())
    n = int(nums[0])
    flow = np.asarray(nums[1 : 1 + n * n]).reshape(n, n)
    dist = np.asarray(nums[1 + n * n : 1 + 2 * n * n]).reshape(n, n)
    return QAPDomain(Path(path).stem, flow, dist, best_known)


def load_orlib_scp(path: str | Path, best_known: float | None = None) -> SetCoverDomain:
    """OR-Library set covering: costs, then for each row the sets covering it."""
    nums = _numbers(Path(path).read_text())
    pos = 0
    n_rows, n_cols = int(nums[pos]), int(nums[pos + 1])
    pos += 2
    costs = np.asarray(nums[pos : pos + n_cols], dtype=np.float64)
    pos += n_cols
    coverage = np.zeros((n_rows, n_cols), dtype=bool)
    for r in range(n_rows):
        count = int(nums[pos])
        pos += 1
        cols = [int(c) - 1 for c in nums[pos : pos + count]]
        pos += count
        coverage[r, cols] = True
    return SetCoverDomain(Path(path).stem, coverage, costs, best_known)


def load_gset(path: str | Path, best_known: float | None = None) -> MaxCutDomain:
    """G-set max-cut: header ``n m`` then one ``u v w`` line per edge."""
    nums = _numbers(Path(path).read_text())
    n, m = int(nums[0]), int(nums[1])
    triples = np.asarray(nums[2 : 2 + 3 * m]).reshape(m, 3)
    edges = triples[:, :2].astype(np.int32) - 1
    weights = triples[:, 2].astype(np.float64)
    return MaxCutDomain(Path(path).stem, n, edges, weights, best_known)


def load_binpacking_falkenauer(path: str | Path, best_known: float | None = None) -> BinPackingDomain:
    """Falkenauer / Scholl format: ``n``, ``capacity``, then one size per line."""
    nums = _numbers(Path(path).read_text())
    n = int(nums[0])
    capacity = float(nums[1])
    sizes = np.asarray(nums[2 : 2 + n], dtype=np.float64)
    return BinPackingDomain(Path(path).stem, sizes, capacity, best_known)


def load_knapsack(path: str | Path, best_known: float | None = None) -> KnapsackDomain:
    """Plain-text 0/1 knapsack: ``n capacity`` then one ``value weight`` pair per line.

    Unlike TSPLIB or QAPLIB there is no single canonical knapsack file format;
    the layout parsed here is the one used by most teaching datasets and by the
    generators in Pisinger's instance suite once the metadata header is
    stripped. Comment lines beginning with ``#`` are ignored.
    """
    text = "\n".join(
        ln for ln in Path(path).read_text().splitlines() if not ln.strip().startswith("#")
    )
    nums = _numbers(text)
    if len(nums) < 2:
        raise ValueError(f"{path}: not a recognisable knapsack instance")
    n = int(nums[0])
    capacity = float(nums[1])
    pairs = np.asarray(nums[2 : 2 + 2 * n], dtype=np.float64).reshape(n, 2)
    return KnapsackDomain(Path(path).stem, weights=pairs[:, 1], values=pairs[:, 0],
                          capacity=capacity, best_known=best_known)


_EXT_DISPATCH = {
    ".tsp": load_tsplib,
    ".vrp": load_cvrplib,
    ".dat": load_qaplib,
}


def load_any(path: str | Path, kind: str | None = None, **kwargs):
    """Best-effort dispatch, by explicit ``kind`` or by file extension."""
    path = Path(path)
    if kind:
        table = {
            "tsp": load_tsplib,
            "cvrp": load_cvrplib,
            "vrptw": load_solomon,
            "pfsp": load_taillard_pfsp,
            "jssp": load_taillard_jssp,
            "qap": load_qaplib,
            "setcover": load_orlib_scp,
            "maxcut": load_gset,
            "binpacking": load_binpacking_falkenauer,
            "knapsack": load_knapsack,
        }
        return table[kind](path, **kwargs)
    fn = _EXT_DISPATCH.get(path.suffix.lower())
    if fn is None:
        raise ValueError(f"cannot infer instance type for {path}; pass kind=")
    return fn(path, **kwargs)
