# Research design

## The question, stated precisely

The capstone title asks where the limits of state-of-the-art algorithms for
combinatorial optimisation lie. That phrasing hides three distinct questions,
and separating them is most of the methodological work.

**Q1 (scaling).** For each problem family and each algorithm, at what instance
size does solution quality fall outside a stated tolerance of the best
achievable? This is the sense of "limit" most readers assume.

**Q2 (structure).** Holding size fixed, which structural properties of an
instance cause an algorithm to fail? Clustering, constraint tightness,
value correlation, neutrality. This matters more in practice than Q1, because
practitioners rarely control instance size but often face a particular structure.

**Q3 (generality).** How much of state-of-the-art performance comes from the
search strategy, and how much from hand-built domain knowledge? Answering it
requires an algorithm that provably has no domain knowledge, which is what the
domain barrier (ADR 0001) and UPHH (ADR 0002) exist to provide.

Q3 is the one that carries a novel contribution; Q1 and Q2 are the measurements
that make its answer interpretable.

## Design

**Factors.** Algorithm (9 baselines, 1 unified method, 10 ablation variants,
plus exact references), problem (10 across 4 families), instance size (swept per
family), instance structure (swept per family), and seed (repetitions).

**Blocking.** Every solver sees a bit-identical instance, rebuilt from the same
generator seed rather than reused, so no solver inherits cached work another one
paid for. Every solver gets the same dual budget.

**Randomisation.** Each (solver, instance, repetition) cell draws its own stream
from a spawned seed sequence, so streams are independent and variance estimates
are not correlated across cells.

**Response variables.** Primary: percentage gap to reference. Secondary: wall
seconds and objective evaluations consumed, feasibility, and the full anytime
trace. The trace is retained because Q1 is partly about *convergence*: an
algorithm within one percent after two seconds and then stuck has a different
limit from one still improving at the buzzer, and only the anytime curve
distinguishes them.

## The reference problem, and how it is handled

Percentage gaps require something to be a gap *to*. Three tiers are used, and
which tier applies is recorded per row rather than averaged over:

1. **Proven optima.** Knapsack via dynamic programming; job shop, flow shop and
   small TSP via CP-SAT solved to optimality within the budget.
2. **Valid analytic bounds.** Bin packing's material bound, the Dantzig
   fractional relaxation for knapsack, machine-load and job-total bounds for
   scheduling, the two-nearest-neighbours bound for the TSP, a radial fleet
   bound for the CVRP, a sorted flow-distance pairing bound for the QAP.
3. **Best found across the experiment**, used only where nothing better exists.

Tier 3 systematically *understates* gaps, because the reference is achievable by
construction. Any finding resting on tier 3 is therefore stated as a lower bound
on the true gap. Tiers 1 and 2 are what calibrate the rest: the packing family
is in the study largely so that behaviour on the ground-truth domains can be
compared against behaviour on the domains where only tier 3 is available.

## Instance design

Generated instances give dense, even coverage of the size axis; public library
instances (TSPLIB, CVRPLIB, Solomon, Taillard, QAPLIB, OR-Library, G-set) anchor
absolute quality to published values. Both are used, and they are
interchangeable everywhere downstream.

Structural sweeps built into the generators, each chosen because it is known to
change the landscape rather than merely the scale:

| Family | Structural factor | Why |
|---|---|---|
| Routing | uniform vs clustered points | Clustering creates easy local structure and a hard global assembly problem |
| CVRP | capacity tightness 0.6 to 0.95 | Separates "large" from "constrained", routinely conflated |
| VRPTW | time-window width | Controls how much of the search space is feasible at all |
| Knapsack | uncorrelated / weak / strong | Strong correlation defeats density-ordered greedy completely |
| Bin packing | uniform / hard / triplet | Triplet instances have a known optimum of exactly n/3 full bins |
| QAP | random vs grid | Grid distances mirror the nug/tai families |
| Max-cut | degree, signed weights | Controls the density of local optima |

## Analyses

**Scaling limits.** Largest size whose mean gap stays under a threshold *and*
for which every smaller tested size also passed. A solver that squeaks under the
bar at one size after failing at a smaller one has not demonstrated it holds to
that size, and reporting the raw maximum would flatter it.

**Domination.** Win rate and mean shortfall per (domain, solver). Frequency and
magnitude answer different questions: a solver rarely best but never far behind
is the safer default, and only reporting wins hides that.

**Performance profiles.** Dolan-More, over all instances. The fairest single
picture because it does not let one badly scaled domain dominate the aggregate.
Read at both ends: `rho(1)` is the win rate, the large-`tau` value is
reliability.

**Convergence decomposition.** Share of total improvement in the first tenth of
the budget versus the last half, normalised per run.

**Ablation.** Mean gap of each UPHH variant against the full method, per domain.
Negative deltas are reported as readily as positive ones.

## Threats to validity, and what is done about each

**Implementation quality confounds algorithm quality.** The most serious threat
in any benchmarking study. Mitigations: baselines share the operator library, so
a poor operator hurts everyone equally; the packing domains provide ground truth
that catches objective bugs; and the delta-consistency test asserts exact
agreement between incremental and full evaluation across all operators and
domains. This threat is not eliminated, and the honest statement is that results
bound what *these implementations* achieve under *this* budget.

**The barrier handicaps specialists.** Tabu search cannot use attribute-based
tabu; GRASP cannot use path relinking. The handicap biases the study against
specialists and therefore in favour of its own novel method, which is the wrong
direction. It is recorded in ADR 0001 and stated wherever tabu results are
discussed.

**Wall-clock budgets are machine dependent.** Hence dual-currency accounting and
reporting of both, with the environment recorded in every results bundle.

**UPHH was developed against these ten domains.** Overfitting risk is real.
Mitigations: structural parameters were fixed before the final benchmark rather
than swept against it, and the ablation reports every component's contribution
including the unflattering ones. The genuinely convincing test would be a new
domain added after the design froze, which is the first item of future work.

**Short budgets favour fast-converging methods.** Three to ten seconds per run
is short by the standards of the routing literature, where hours are normal. The
convergence decomposition exists to make this visible rather than to hide it,
and the finding it supports is about anytime behaviour, not about asymptotic
quality.

## What the study can and cannot conclude

It can say, for these implementations under these budgets, where each method's
quality degrades as size and structure vary, and how much of the specialists'
advantage survives when domain knowledge is removed.

It cannot say that any method is state of the art in absolute terms. Concorde
solves TSP instances to proven optimality at sizes far beyond anything here, and
LKH gets within a fraction of a percent in seconds. The comparison being made is
between *general-purpose search strategies under a common protocol*, and that
scope is stated rather than implied.
