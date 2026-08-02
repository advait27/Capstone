"""Instance and search-state features.

Two distinct jobs are done here.

**Landscape probing** runs once, before the search proper, and spends a small
slice of the budget characterising the instance: how rugged it is, how much
neutrality it contains, how expensive each operator is, and which operators
produce improvements at all. The unified algorithm uses this to seed its bandit
priors instead of starting from complete ignorance, and the analysis uses it to
explain *why* an algorithm fails on a given family rather than merely recording
that it does.

**Search-state features** are computed continuously and discretised into a small
number of context buckets. The controller keeps a separate bandit per bucket, so
"which operator is best" can be answered differently during the initial descent
than during a late-stage stagnation. That is the mechanism that lets one policy
behave like a hill climber early and like a diversifier later without anyone
scripting the transition.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.budget import Budget
from ..core.domain import HeuristicType, ProblemDomain
from ..core.rng import Rng

__all__ = ["LandscapeProfile", "probe_landscape", "SearchState", "N_CONTEXTS"]


@dataclass
class LandscapeProfile:
    """What a short random walk reveals about an instance."""

    size: int
    encoding: str
    n_heuristics: int
    objective_scale: float
    ruggedness: float
    """Lag-1 autocorrelation of the random walk. Near 1 is smooth, near 0 is rugged."""
    neutrality: float
    """Fraction of random moves that leave the objective unchanged."""
    improvement_rate: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per-heuristic fraction of applications that improved the incumbent."""
    mean_cost: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per-heuristic mean budget consumed per application, in evaluations."""
    mean_gain: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per-heuristic mean objective improvement per application, scale-normalised.

    Distinct from ``improvement_rate``, and the distinction matters. A cheap
    mutation improves a random-walk incumbent *often* but by a trivial amount; a
    composite descent improves it rarely but enormously. Ranking a portfolio by
    frequency alone systematically discards the operators that actually carry
    the search.
    """
    mean_seconds: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per-heuristic mean wall time per application.

    Kept separately from ``mean_cost`` because the two can diverge: an operator
    that scans a large neighbourhood cheaply in numpy consumes little evaluation
    budget but real time. Portfolio sizing has to use whichever currency will
    actually bind, and on the routing domains that is time.
    """
    seconds_per_application: float = 0.0
    """Mean wall time of one probe step."""
    mean_fraction: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """Per-heuristic share of the total budget consumed by one application.

    Expressed as a fraction of the whole budget rather than in seconds or
    evaluations, because a run is bounded by *both* currencies and either may
    bind. Measuring in fractions means the forecast is correct under either
    limit, and -- importantly -- it is deterministic whenever the evaluation
    currency is the binding one, so evaluation-budgeted runs reproduce exactly.
    """
    fraction_per_application: float = 0.0
    """Mean budget fraction consumed by one probe step."""

    def as_dict(self) -> dict:
        return {
            "size": self.size,
            "encoding": self.encoding,
            "n_heuristics": self.n_heuristics,
            "objective_scale": self.objective_scale,
            "ruggedness": self.ruggedness,
            "neutrality": self.neutrality,
        }


def probe_landscape(
    domain: ProblemDomain,
    budget: Budget,
    rng: Rng,
    walk_steps: int = 40,
    slot: int = 0,
    scratch: int = 1,
) -> LandscapeProfile:
    """Characterise the instance with a bounded random walk.

    Cost is capped at a few percent of the total budget. This is charged to the
    unified algorithm's own budget, not exempted from it, because a method that
    needs an expensive pre-analysis to win has not really won.
    """
    n_h = domain.n_heuristics()
    improvements = np.zeros(n_h)
    applications = np.zeros(n_h)
    costs = np.zeros(n_h)
    seconds = np.zeros(n_h)
    fractions = np.zeros(n_h)
    gains = np.zeros(n_h)
    probe_started = budget.fraction_used
    probe_ceiling = probe_started + 0.08

    values: list[float] = []
    neutral = 0
    total = 0

    current = domain.get_objective(slot)
    values.append(current)
    muts = domain.heuristics_of_type(HeuristicType.MUTATION) or list(range(n_h))

    for step in range(walk_steps):
        # The probe is charged to the run's own budget, and on the expensive
        # domains a fixed step count can eat a large share of a short run. Cap
        # it at a few percent of wall time so profiling never crowds out the
        # search it is meant to inform.
        if budget.exhausted or (step > 4 and budget.fraction_used > probe_ceiling):
            break
        # Round-robin rather than random: the probe's main job is costing
        # every heuristic, and random sampling leaves some unmeasured.
        h = step % n_h if step < n_h else int(rng.choice(muts))
        before_evals = budget.evaluations_used
        before_time = budget.elapsed
        before_fraction = budget.fraction_used
        domain.intensity_of_mutation = 0.2
        domain.depth_of_search = 0.2
        candidate = domain.apply_heuristic(h, slot, scratch, rng)
        spent = budget.evaluations_used - before_evals

        applications[h] += 1
        costs[h] += spent
        seconds[h] += budget.elapsed - before_time
        fractions[h] += max(0.0, budget.fraction_used - before_fraction)
        total += 1
        if abs(candidate - current) < 1e-12:
            neutral += 1
        if candidate < current - 1e-12:
            improvements[h] += 1
            gains[h] += current - candidate

        values.append(candidate)
        domain.copy_solution(scratch, slot)
        current = candidate

    arr = np.asarray(values, dtype=float)
    if arr.size > 3 and float(np.std(arr)) > 1e-12:
        centred = arr - arr.mean()
        denom = float((centred**2).sum())
        ruggedness = float((centred[:-1] * centred[1:]).sum() / denom) if denom > 0 else 0.0
    else:
        ruggedness = 1.0

    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(applications > 0, improvements / np.maximum(applications, 1), 0.0)
        mean_cost = np.where(applications > 0, costs / np.maximum(applications, 1), 1.0)
        mean_secs = np.where(applications > 0, seconds / np.maximum(applications, 1), 0.0)
        mean_gain = np.where(applications > 0, gains / np.maximum(applications, 1), 0.0)
        mean_frac = np.where(applications > 0, fractions / np.maximum(applications, 1), 0.0)

    consumed = max(1e-12, budget.fraction_used - probe_started)
    sampled = applications > 0
    observed_secs = float(np.mean(mean_secs[sampled])) if sampled.any() else 0.0
    observed_frac = float(np.mean(mean_frac[sampled])) if sampled.any() else 0.0
    per_application = observed_secs if observed_secs > 0 else 1e-9
    frac_per_application = observed_frac if observed_frac > 0 else consumed / max(1, total)
    # Unprobed heuristics inherit the observed mean rather than zero, so a
    # never-sampled expensive operator is not mistaken for a free one.
    mean_secs = np.where(sampled, mean_secs, per_application)
    mean_frac = np.where(sampled, mean_frac, frac_per_application)

    return LandscapeProfile(
        size=domain.size,
        encoding=str(domain.encoding.value),
        n_heuristics=n_h,
        objective_scale=float(max(1e-9, abs(np.median(arr)))),
        ruggedness=float(np.clip(ruggedness, -1.0, 1.0)),
        neutrality=float(neutral / max(1, total)),
        improvement_rate=rate,
        mean_gain=mean_gain / max(1e-9, abs(float(np.median(arr)))),
        mean_cost=np.maximum(mean_cost, 1e-6),
        mean_seconds=np.maximum(mean_secs, 1e-9),
        seconds_per_application=float(max(per_application, 1e-9)),
        mean_fraction=np.maximum(mean_frac, 1e-12),
        fraction_per_application=float(max(frac_per_application, 1e-12)),
    )


# ----------------------------------------------------------------------
# search-state context
# ----------------------------------------------------------------------

N_CONTEXTS = 6
"""Number of discrete context buckets the controller maintains bandits for."""


@dataclass
class SearchState:
    """Live view of how the search is going, discretised into a context bucket.

    Three signals define the context: how far through the budget the run is, how
    long since the incumbent last improved, and how far the current solution has
    drifted above the best one. Crossing them into six buckets is a deliberate
    compromise: enough resolution for the controller to distinguish "descending"
    from "stuck", few enough that each bucket accumulates sufficient observations
    to learn from within a single run.
    """

    progress: float = 0.0
    stagnation: int = 0
    stagnation_scale: int = 100
    relative_excess: float = 0.0

    def context(self) -> int:
        stalled = self.stagnation >= self.stagnation_scale
        if self.progress < 0.15:
            phase = 0
        elif self.progress < 0.75:
            phase = 1
        else:
            phase = 2
        return phase * 2 + (1 if stalled else 0)

    def update(self, progress: float, stagnation: int, current: float, best: float) -> None:
        self.progress = float(progress)
        self.stagnation = int(stagnation)
        denom = max(abs(best), 1e-9)
        self.relative_excess = float((current - best) / denom)

    def as_dict(self) -> dict:
        return {
            "progress": self.progress,
            "stagnation": self.stagnation,
            "relative_excess": self.relative_excess,
            "context": self.context(),
        }
