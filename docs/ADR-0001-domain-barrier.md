# ADR 0001: Adopt a HyFlex-style domain barrier

**Status:** accepted
**Date:** 2026-07-30

## Context

The project compares state-of-the-art algorithms across ten combinatorial
optimisation problems and then asks whether one algorithm can cover all ten.
That second question only means something if "one algorithm" is enforceable.

The obvious implementation is a shared `Solver` interface with each solver free
to inspect the problem it was handed. Nothing then stops a solver from checking
`isinstance(domain, TSPDomain)` and switching to a hand-tuned path. The
comparison degrades into a comparison of ten special cases wearing a common
class name, and the headline claim becomes unfalsifiable.

## Decision

Adopt the HyFlex protocol (Ochoa et al., 2012), the interface used by the CHeSC
cross-domain heuristic search competition. Solvers interact with a problem only
through:

- `n_heuristics()` and `heuristics_of_type(kind)` -- how many operators exist and
  whether each is a mutation, a ruin-and-recreate, a local search, or a crossover
- `apply_heuristic(index, src, dst, rng) -> float` -- apply operator `index` to
  memory slot `src`, write to `dst`, return the resulting objective
- `get_objective(slot)`, `copy_solution(src, dst)`, `set_memory_size(n)`
- two real-valued controls, `depth_of_search` and `intensity_of_mutation`

No access to encodings, instance data, or problem identity.

## Consequences

**What this buys.** Any solver above the barrier is provably problem-independent.
Performance differences between UPHH and the baselines measure search strategy,
because domain knowledge is not available to either. The claim "this one
algorithm solves all ten" is checkable rather than asserted.

**What it costs, and this is worth stating plainly.** Some genuinely strong
techniques become unimplementable. Classical tabu search forbids specific move
*attributes*, which requires knowing what a move looks like; the barrier-legal
substitute here forbids returning to recently visited objective values and is
weaker. GRASP's path relinking needs a distance measure between solutions.
Lin-Kernighan needs the tour structure. The barrier therefore *understates* what
a specialist can do.

That understatement is acceptable, and arguably useful, because it biases the
study against its own novel contribution. If UPHH still competes under a
handicap applied only to the general method, the result is stronger than it
would be under a looser protocol. Where the handicap is likely to be material --
tabu search especially -- the results say so rather than leaving the reader to
infer it.

**Escape hatch.** Exact solvers (knapsack DP, CP-SAT models, analytic bounds)
break the barrier deliberately. They are never compared against the heuristics on
equal terms; their job is to supply ground truth so that a gap is a gap to a real
optimum rather than to whatever the best heuristic happened to find. They are
labelled `exact.*` throughout so no reader mistakes them for candidate methods.

## Alternatives considered

**Free access with a code-review convention.** Cheapest to build, unenforceable,
and the resulting claim would rest on the author's word. Rejected.

**Separate interfaces per encoding.** Would allow richer operators, but a solver
would then need four implementations and "one algorithm for all ten problems"
would become "four algorithms". Rejected: it dissolves the research question.

**Full HyFlex compliance including its exact heuristic taxonomy.** Considered and
mostly adopted. The one deviation is that operators may return an exact objective
*delta* instead of forcing a full re-evaluation, which HyFlex does not model. See
ADR 0003.
