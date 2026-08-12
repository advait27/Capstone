# ADR 0003: Objective caching, delta evaluation and budget accounting

**Status:** accepted
**Date:** 2026-07-30

## Context

Comparing a depth-first exact method against a population metaheuristic requires
a shared stopping rule, and comparing a constant-time 2-opt delta on a TSP tour
against a full O(n*m) job-shop decode requires a shared notion of what an
"evaluation" costs. Get either wrong and the results measure the accounting
rather than the algorithms.

Three specific tensions:

- Wall-clock time is what practitioners care about and what the literature
  reports, but it is machine dependent and not reproducible across hardware.
- Delta evaluation is the difference between a usable and an unusable local
  search at scale, but charging a delta as a full evaluation would misrepresent
  every local search in the study.
- Operators are shared across problems by design (ADR 0001), yet whether a given
  move can be costed incrementally is entirely problem specific.

## Decision

**Dual-currency budget.** Every run is bounded by both `wall_seconds` and
`evaluations` and stops at whichever binds first. Both are reported. Adaptive
components read `budget.fraction_used`, which takes whichever currency is
further along, so behaviour is identical under either limit.

**Optional delta hooks.** Operators ask the domain whether it can cost a move
incrementally (`delta_two_opt`, `delta_or_opt`, `delta_swap`, `delta_flip`,
`insertion_cost`). Present, the operator takes the fast path and charges a
fractional evaluation. Absent, it invalidates the cache and the domain
re-evaluates in full. The same operator code is therefore optimal on TSP at
n = 5000 and correct on JSSP at n = 20.

**Fractional charging.** A delta move that scans `k` candidates charges
`k / n` evaluations. Charging each delta as a full evaluation would make the
TSP's constant-time 2-opt look as expensive as a job-shop decode and would
invert the entire cost ranking of the portfolio.

**An explicit three-state cache contract.** Each solution carries a cached
objective with two flags, `dirty` and `absolute`. After any operator runs, the
barrier reconciles in priority order: dirty means the operator could not cost its
change, so pay for a full evaluation; absolute means the operator already wrote
the exact objective, so use it and ignore any delta also reported; otherwise
apply the reported delta.

That third state is not decoration. Local searches without a delta hook end up
knowing the exact final objective anyway, because they evaluated it in full to
decide their last move. The natural implementation records it with
`set_objective` *and* returns the accumulated delta, and a two-state contract
then applies the delta on top of an already-correct value.

The consequence was not a crash. It was silent, plausible, monotone
over-improvement: knapsack runs reporting **57306 to 64134 against a proven
dynamic-programming optimum of 57337**. Four of ten solvers returned values above
the optimum while every feasibility check passed, because the solutions really
were feasible; only the arithmetic was wrong. Under a metric like TSP tour length
with no ground truth available, the same bug would have produced a
publication-ready table of results that were simply false.

## Consequences

`tests/test_domains.py::test_delta_evaluation_matches_full_evaluation` asserts,
for every operator on all ten domains, that the cached objective equals a
from-scratch evaluation. Measured worst-case relative error across the full
suite is 3.7e-15, which is floating-point noise. This test is the single most
important one in the repository and is the reason the accounting can be trusted.

`test_knapsack_heuristics_never_beat_the_dp_optimum` is the backstop: it runs
every solver against a proven optimum and fails on any result above it. It is
the check that originally surfaced the defect, and it is worth keeping precisely
because it depends on ground truth rather than on internal consistency.

The general lesson, recorded here because it generalises well beyond this
repository: **an optimiser with a bug in its objective accounting does not fail
loudly, it wins.** Every incremental-evaluation scheme needs an independent
oracle, and the cheapest useful oracle is a domain small enough to solve exactly.
