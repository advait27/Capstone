# ADR 0002: Design of the unified portfolio hyper-heuristic (UPHH)

**Status:** accepted
**Date:** 2026-07-30

## Context

The capstone requires a single algorithm that covers all ten problems. The
selection hyper-heuristic literature offers a well-trodden template: choose a
low-level heuristic by some adaptive rule, apply it, accept or reject by some
criterion. Straightforward implementations of that template are reliably
mediocre, and it is worth being precise about why, because each reason is a
design requirement.

1. **Operators have wildly different costs.** A single bit flip and a full
   variable-neighbourhood descent are both one "application". Rewarding raw
   improvement makes the expensive operator look excellent right up to the point
   where it has consumed the entire budget.
2. **Usefulness is non-stationary.** The operator that drives the first descent
   is rarely the one that escapes a late plateau. A policy averaging over the
   whole run cannot express that.
3. **Perturbation and intensification are coupled.** Whether a given
   perturbation deserves a follow-up descent, and which one, differs between the
   TSP and the job shop. Most implementations hardcode "always descend after
   perturbing", which is a guess.
4. **Acceptance matters as much as selection**, and the best criterion is
   landscape dependent. Fixing it is the single most damaging arbitrary choice
   available.
5. **Objective scales differ by six orders of magnitude** across these ten
   domains. Any constant with units in it will silently turn the algorithm into
   a hill climber on some domains and a random walk on others.

## Decision

Five mechanisms, each addressing one of the above.

**Compound arms.** The unit of choice is a pair `(perturbation, local search)`,
with `None` permitted in either slot, plus recombination arms that draw a
partner from the elite pool. Roughly 25 to 50 arms depending on the domain's
portfolio. Requirement 3.

**Context-conditioned bandits.** Search state is discretised into six buckets
(early/middle/late progress crossed with progressing/stalled) and each holds its
own bandit. Because six contexts times fifty arms is more cells than a short run
can fill, a context bandit is used only once it has accumulated a warm-up count;
until then selection falls back to a pooled global bandit that every update also
feeds. Requirement 2.

**Cost-normalised credit.** Reward is
`(improvement + 3 * breakthrough) / (objective_scale * evaluations_consumed)`,
then divided by a decaying running maximum to keep it O(1). The breakthrough
term weights new global bests above mere local improvement; the division by
consumed budget is what stops requirement 1 from biting. Default policy is
discounted UCB with `gamma = 0.995`, giving an effective memory of about 200
pulls.

**Acceptance portfolio.** Five criteria (strict descent, equal-or-better, late
acceptance, Metropolis, record-to-record) selected by an outer bandit every 60
iterations on the segment's accumulated reward. Every criterion is scale-free:
late acceptance compares against values the search itself produced, Metropolis
anchors its temperature to a running estimate of the typical uphill step, and
record-to-record uses a relative deviation. Requirements 4 and 5.

**Elites and structured restarts.** A pool of five distinct-valued elites
supports recombination and gives restarts a destination. On stagnation, 75
percent of restarts resume from an elite with a heavy ruin-and-recreate kick and
25 percent start fresh. Per-arm step size follows a one-fifth rule: success
intensifies that arm, failure diversifies it, both bounded so no arm degenerates.

**Landscape probe.** Before the search proper, a short random walk (40 steps,
charged to the run's own budget, not exempted) measures ruggedness, neutrality,
per-heuristic improvement rate and per-heuristic cost. These seed the bandit
priors so the controller does not rediscover at full price what a cheap probe
already established. The measurements are also reported, because they explain
*why* a domain is hard rather than only recording that it is.

## Consequences

Ten named variants exist, differing only by configuration flags -- never by
implementation -- so the ablation table attributes performance to individual
mechanisms rather than to the bundle. `uphh_minimal` (no context, no probe, no
crossover, strict descent, epsilon-greedy) is the textbook selection
hyper-heuristic and serves as the internal control.

The main risk is overfitting the design to the ten domains it was developed
against. The honest mitigation is that the ablations are reported whichever way
they come out: a component with a negative contribution is stated as such rather
than quietly dropped, and the structural parameters (six contexts, 60-iteration
segments, `gamma = 0.995`) were fixed before the final benchmark rather than
swept against it.

## Alternatives considered

**Offline algorithm selection**, training a classifier from instance features to
the best algorithm. Strong published results, but it needs a training corpus and
answers a different question: it selects among specialists rather than
demonstrating that one general method can cover the space.

**Genetic-programming heuristic generation.** Evolve new low-level heuristics
rather than select among existing ones. More ambitious and a plausible follow-on,
but it needs far more budget per instance and would leave no clean comparison
against the baselines.

**A fixed portfolio run in parallel with budget splitting.** A strong and honest
baseline, and effectively what the per-domain results table already shows. It is
not a single algorithm, so it does not answer the question posed.
