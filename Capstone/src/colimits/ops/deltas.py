"""Optional incremental-evaluation hooks.

An operator is written once and reused across every problem that shares an
encoding. But the *cost* of applying it varies enormously: a 2-opt move on a TSP
tour can be costed in constant time from four distance-matrix lookups, while the
same structural move on a job-shop schedule changes the critical path and forces
a full O(n*m) decode.

Rather than fork the operator library per problem, operators ask the domain
whether it can cost the move incrementally. If it can, the operator takes the
fast path and charges a fractional evaluation. If it cannot, the operator falls
back to invalidating the cache and letting the domain re-evaluate in full.

The practical consequence is that the same code path is optimal on TSP at
n = 5000 and correct on JSSP at n = 20, which is what makes a like-for-like
scaling study across problem families possible at all.
"""

from __future__ import annotations

from typing import Any

__all__ = ["delta_hook", "has_delta", "DELTA_SWAP", "DELTA_TWO_OPT", "DELTA_OR_OPT", "DELTA_FLIP"]

DELTA_SWAP = "delta_swap"
DELTA_TWO_OPT = "delta_two_opt"
DELTA_OR_OPT = "delta_or_opt"
DELTA_FLIP = "delta_flip"


def delta_hook(domain: Any, name: str):
    """Return the domain's delta function ``name``, or ``None`` if absent."""
    fn = getattr(domain, name, None)
    return fn if callable(fn) else None


def has_delta(domain: Any, name: str) -> bool:
    return delta_hook(domain, name) is not None
