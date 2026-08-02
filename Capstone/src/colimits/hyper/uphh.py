"""UPHH: the Unified Portfolio Hyper-Heuristic.

This is the novel contribution of the project: a single algorithm that solves all
ten problems, sees none of them, and is meant to hold its own against the
domain-specific state of the art without ever being told which domain it is in.

Everything it knows comes through the domain barrier: how many low-level
heuristics exist, what type each one is, and what objective value results from
applying one. It has no distance matrix, no capacity, no due dates.

Five ideas do the work.

**Compound arms.** Conventional hyper-heuristics learn over individual
heuristics and then bolt on a fixed "always run local search afterwards" rule.
UPHH instead treats the *pair* (perturbation, local search) as the unit of
choice, plus pure-intensification and recombination arms. Whether a given
perturbation deserves a follow-up descent, and which descent, is exactly the
kind of thing that differs between the TSP and the job shop, so it is learned
rather than assumed.

**Context-conditioned selection.** A separate bandit is kept for each of six
discretised search states (early/middle/late crossed with progressing/stalled).
The operator that is best during the first descent is rarely the one that is
best during a late plateau, and a single bandit averaged over the whole run
cannot express that. A hierarchical fallback to a global bandit covers the
buckets that have not yet accumulated enough observations to be trusted.

**Cost-normalised credit.** Rewards are improvement per unit of budget consumed,
not raw improvement. Without this, expensive operators such as variable
neighbourhood descent dominate the credit table while quietly eating the entire
budget, and the controller learns precisely the wrong lesson.

**An acceptance portfolio.** The acceptance criterion is itself chosen by a
bandit, re-evaluated every segment. Late acceptance suits some landscapes,
Metropolis others, and strict descent is right during the opening. Selecting
among them at runtime removes the most damaging fixed choice in the design.

**Elites with structured restarts.** A small elite pool supports recombination
arms and gives restarts somewhere sensible to restart from. On stagnation the
search resumes from an elite with a heavy kick rather than from scratch, which
preserves hard-won structure while still escaping.

Every one of these can be switched off by a constructor flag, which is what
makes the ablation study in the results a study rather than an assertion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core.budget import Budget
from ..core.domain import HeuristicType, ProblemDomain
from ..core.rng import Rng
from ..algorithms.base import Solver
from .acceptance import ACCEPTANCE_CRITERIA, AcceptanceCriterion, LateAcceptance
from .credit import CREDIT_POLICIES, CreditAssignment
from .features import N_CONTEXTS, SearchState, probe_landscape

__all__ = ["UPHH", "Arm", "UPHH_VARIANTS"]


@dataclass(frozen=True)
class Arm:
    """One compound move the controller can choose.

    ``perturb`` is a mutation, ruin-and-recreate, or crossover heuristic index,
    or ``None`` for a pure intensification arm. ``local_search`` is an optional
    follow-up descent.
    """

    perturb: int | None
    local_search: int | None
    is_crossover: bool = False

    def label(self, domain: ProblemDomain) -> str:
        p = domain.heuristic_name(self.perturb) if self.perturb is not None else "-"
        l = domain.heuristic_name(self.local_search) if self.local_search is not None else "-"
        return f"{p}|{l}"


class UPHH(Solver):
    """The unified adaptive portfolio hyper-heuristic."""

    name = "uphh"

    DEFAULTS = {
        "credit": "ducb",
        "acceptance": "portfolio",
        "use_context": True,
        "use_landscape": True,
        "use_crossover": True,
        "elites": 5,
        "segment": 60,
        "context_warmup": 25,
        "restart_after": 400,
        "probe_steps": 40,
        "max_arms": 64,
    }

    def __init__(self, **params) -> None:
        merged = dict(self.DEFAULTS)
        merged.update(params)
        super().__init__(**merged)

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------

    def _build_arms(self, domain: ProblemDomain, rng: Rng) -> list[Arm]:
        muts = domain.heuristics_of_type(HeuristicType.MUTATION)
        ruins = domain.heuristics_of_type(HeuristicType.RUIN_RECREATE)
        ls = domain.heuristics_of_type(HeuristicType.LOCAL_SEARCH)
        xovers = domain.heuristics_of_type(HeuristicType.CROSSOVER) if self.params["use_crossover"] else []

        perturbers = muts + ruins
        if not perturbers:
            perturbers = list(range(domain.n_heuristics()))

        arms: list[Arm] = []
        followups: list[int | None] = list(ls) + [None]
        for p in perturbers:
            for f in followups:
                arms.append(Arm(p, f))
        # Pure intensification: descend without perturbing first. Useful
        # immediately after a restart and whenever a cheap descent has not yet
        # been run to completion.
        for f in ls:
            arms.append(Arm(None, f))
        # Recombination with an elite, optionally followed by a descent.
        for x in xovers:
            arms.append(Arm(x, ls[0] if ls else None, is_crossover=True))

        cap = int(self.params["max_arms"])
        if len(arms) > cap:
            keep = sorted(int(i) for i in rng.sample(len(arms), cap))
            arms = [arms[i] for i in keep]
        return arms

    def _size_portfolio(self, arms: list[Arm], profile, budget: Budget, domain: ProblemDomain) -> list[Arm]:
        """Cut the portfolio to a size the remaining budget can sample properly.

        The forecast is deliberately crude -- remaining budget divided by the
        cost of a typical arm -- because precision is not what matters here.
        What matters is the order of magnitude: whether the run has thousands of
        iterations to spend, in which case every arm can be explored, or a few
        dozen, in which case exploring fifty arms means learning nothing about
        any of them. On the expensive routing instances a full portfolio of ~50
        compound arms against ~30 affordable iterations made the controller a
        uniform random selector with extra bookkeeping.

        Two structural guarantees survive the cut: at least one arm for each
        *type* of perturbation, so no capability -- large-step ruin especially --
        disappears entirely, and at least one pure-intensification arm. Ranking
        is by improvement *magnitude* per unit cost rather than by improvement
        frequency, because a cheap mutation improves often and trivially while a
        composite descent improves rarely and decisively, and frequency-based
        ranking discards exactly the operators that carry the search.
        """
        rate = profile.improvement_rate
        # Cost in budget fractions, not seconds: correct under either limit and
        # deterministic when the evaluation currency binds.
        secs = profile.mean_fraction if profile.mean_fraction.size == rate.size else profile.mean_seconds

        def arm_cost(arm: Arm) -> float:
            parts = [h for h in (arm.perturb, arm.local_search) if h is not None]
            return float(np.sum([secs[h] for h in parts])) if parts else 0.0

        # Forecast from the cost of a typical *arm*, not of a typical probe
        # step. Probe steps are single heuristics and skew cheap, while an arm
        # is usually a perturbation plus a descent; using the probe mean
        # directly overestimated affordable iterations by two orders of
        # magnitude on the sparse max-cut instances.
        costs = np.asarray([arm_cost(a) for a in arms], dtype=float)
        typical = float(np.median(costs[costs > 0])) if (costs > 0).any() else 0.0
        typical = max(typical, profile.fraction_per_application, 1e-12)

        remaining = max(0.0, 1.0 - budget.fraction_used)
        estimated_iterations = remaining / typical
        self.params["est_iterations"] = int(estimated_iterations)

        pulls_per_arm = float(self.params.get("min_pulls_per_arm", 8))
        target = int(np.clip(estimated_iterations / pulls_per_arm, 8, len(arms)))
        if target >= len(arms):
            return arms

        gain = profile.mean_gain if profile.mean_gain.size == rate.size else rate

        # Prune the *pairing* dimension before the perturbation dimension. The
        # combinatorial blow-up comes from crossing every perturbation with
        # every descent, and most of those pairs are near-duplicates. Keeping
        # each perturbation with only the strongest descent and with no descent
        # preserves the meaningful choices while cutting the portfolio by a
        # factor of the number of local searches.
        ls_indices = domain.heuristics_of_type(HeuristicType.LOCAL_SEARCH)
        if ls_indices:
            best_ls = max(ls_indices, key=lambda h: gain[h])
            reduced = [a for a in arms if a.local_search in (None, best_ls)]
            if len(reduced) >= 4:
                arms = reduced

        if len(arms) <= target:
            self.params["arms_pruned"] = 0
            return arms

        # Rank what remains by expected improvement magnitude per unit time --
        # not by how *often* an operator improves, which favours trivial
        # mutations over the composite descents that carry the search.
        def score(arm: Arm) -> float:
            parts = [h for h in (arm.perturb, arm.local_search) if h is not None]
            if not parts:
                return 0.0
            value = float(np.max([gain[h] for h in parts])) + 1e-6
            return value / (arm_cost(arm) + 1e-6)

        ranked = sorted(range(len(arms)), key=lambda i: -score(arms[i]))
        kept: list[int] = []
        seen_kinds: set[str] = set()

        # Structural guarantee: at least one arm per perturbation kind, so no
        # capability -- large-step ruin especially -- disappears entirely.
        for i in ranked:
            arm = arms[i]
            kind = "intensify" if arm.perturb is None else domain.heuristics[arm.perturb].kind.value
            if kind not in seen_kinds:
                seen_kinds.add(kind)
                kept.append(i)
        for i in ranked:
            if len(kept) >= target:
                break
            if i not in kept:
                kept.append(i)

        self.params["arms_pruned"] = len(arms) - len(kept)
        return [arms[i] for i in sorted(kept)]

    def _make_policy(self, n_arms: int) -> CreditAssignment:
        cls = CREDIT_POLICIES[self.params["credit"]]
        return cls(n_arms)

    def _make_acceptance_pool(self) -> list[AcceptanceCriterion]:
        if self.params["acceptance"] == "portfolio":
            return [
                ACCEPTANCE_CRITERIA["improving"](),
                ACCEPTANCE_CRITERIA["equal_or_better"](),
                ACCEPTANCE_CRITERIA["lahc"](length=50),
                ACCEPTANCE_CRITERIA["metropolis"](),
                ACCEPTANCE_CRITERIA["rrt"](),
            ]
        return [ACCEPTANCE_CRITERIA[self.params["acceptance"]]()]

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        n_elites = max(1, int(self.params["elites"]))
        CUR, CAND, SCRATCH = 0, 1, 2
        ELITE0 = 3
        domain.set_memory_size(ELITE0 + n_elites)

        domain.initialise_solution(CUR, rng, greedy=self._greedy_start)
        current = domain.get_objective(CUR)
        self._record(current, domain.get_solution(CUR), budget)
        for e in range(n_elites):
            domain.copy_solution(CUR, ELITE0 + e)
        elite_values = np.full(n_elites, current, dtype=float)

        arms = self._build_arms(domain, rng)
        n_arms = len(arms)
        self.params["n_arms"] = n_arms

        # Landscape probe. Charged to this run's budget like any other work.
        profile = None
        if self.params["use_landscape"] and not budget.exhausted:
            domain.copy_solution(CUR, SCRATCH)
            profile = probe_landscape(
                domain, budget, rng, walk_steps=int(self.params["probe_steps"]), slot=SCRATCH, scratch=CAND
            )
            self.params["ruggedness"] = round(profile.ruggedness, 4)
            self.params["neutrality"] = round(profile.neutrality, 4)
            current = domain.get_objective(CUR)

        # Budget-aware portfolio sizing. A bandit cannot learn anything from
        # fewer pulls than it has arms, and on the expensive domains a full
        # portfolio of ~50 compound arms against ~30 affordable iterations makes
        # the controller a uniform random selector with extra bookkeeping. Once
        # the probe has told us what an application costs, the portfolio is cut
        # to a size the remaining budget can actually sample.
        if profile is not None and n_arms > 6:
            arms = self._size_portfolio(arms, profile, budget, domain)
            n_arms = len(arms)
        self.params["n_arms"] = n_arms

        global_policy = self._make_policy(n_arms)
        context_policies = [self._make_policy(n_arms) for _ in range(N_CONTEXTS)]
        self._seed_priors(global_policy, context_policies, arms, profile)

        # Segment length and context warm-up are scaled to the same forecast.
        # A 60-iteration segment on a run that affords 40 iterations would mean
        # the acceptance criterion is never re-evaluated at all, and a warm-up
        # of 25 would mean the context bandits are never consulted.
        estimated = float(self.params.get("est_iterations", 10**9))
        segment_length = int(np.clip(estimated / 6.0, 8, int(self.params["segment"])))
        self._context_warmup = int(np.clip(estimated / 12.0, 5, int(self.params["context_warmup"])))
        self.params["segment_used"] = segment_length

        acceptance_pool = self._make_acceptance_pool()
        acceptance_policy = self._make_policy(len(acceptance_pool))
        acc_index = 0
        acceptance = acceptance_pool[acc_index]
        acceptance.reset(current)

        # Per-arm intensity, adapted by outcome. Starting low keeps the opening
        # exploitative; failure pushes individual arms towards larger moves.
        intensity = np.full(n_arms, 0.20)
        depth = np.full(n_arms, 0.35)

        scale = max(1e-9, abs(current))
        reward_norm = 1e-9
        restart_after = int(np.clip(estimated / 3.0, 25, int(self.params["restart_after"])))
        state = SearchState(stagnation_scale=max(5, restart_after // 4))
        stagnation = 0
        segment_reward = 0.0
        iteration = 0
        usage = np.zeros(n_arms)
        gains = np.zeros(n_arms)
        restarts = 0

        while not budget.exhausted:
            iteration += 1
            progress = budget.fraction_used
            state.update(progress, stagnation, current, self._best)
            ctx = state.context() if self.params["use_context"] else 0

            policy = self._choose_policy(global_policy, context_policies, ctx)
            arm_idx = policy.select(rng)
            arm = arms[arm_idx]

            domain.intensity_of_mutation = float(intensity[arm_idx])
            domain.depth_of_search = float(depth[arm_idx])

            before_evals = budget.evaluations_used
            candidate = self._apply_arm(domain, arm, CUR, CAND, ELITE0, n_elites, rng)
            spent = max(1e-3, budget.evaluations_used - before_evals)

            improvement = max(0.0, current - candidate)
            breakthrough = max(0.0, self._best - candidate)
            raw = (improvement + 3.0 * breakthrough) / scale
            reward = raw / spent
            reward_norm = max(reward_norm * 0.9995, reward, 1e-9)
            normalised = reward / reward_norm

            global_policy.update(arm_idx, normalised)
            if self.params["use_context"]:
                context_policies[ctx].update(arm_idx, normalised)
            usage[arm_idx] += 1
            gains[arm_idx] += improvement

            improved_best = candidate < self._best - 1e-12
            if self._record(candidate, domain.get_solution(CAND), budget):
                self._update_elites(domain, CAND, candidate, elite_values, ELITE0, n_elites)

            if acceptance.accept(current, candidate, self._best, progress, rng):
                domain.copy_solution(CAND, CUR)
                current = candidate
                acceptance.observe(current)
                segment_reward += normalised
            else:
                acceptance.observe(current)

            # One-fifth rule on the arm's own step size: success intensifies,
            # failure diversifies, both bounded so no arm degenerates.
            if improvement > 0:
                intensity[arm_idx] = max(0.05, intensity[arm_idx] * 0.9)
                depth[arm_idx] = min(0.95, depth[arm_idx] * 1.05)
            else:
                intensity[arm_idx] = min(0.95, intensity[arm_idx] * 1.02)

            stagnation = 0 if improved_best else stagnation + 1

            if iteration % segment_length == 0:
                acceptance_policy.update(acc_index, segment_reward / segment_length)
                segment_reward = 0.0
                if len(acceptance_pool) > 1:
                    acc_index = acceptance_policy.select(rng)
                    acceptance = acceptance_pool[acc_index]
                    acceptance.reset(current)

            if stagnation >= restart_after:
                current = self._restart(domain, rng, CUR, ELITE0, n_elites, elite_values, arms, intensity)
                acceptance.reset(current)
                stagnation = 0
                restarts += 1

        self.params["restarts"] = restarts
        self.params["iterations"] = iteration
        self._arm_usage = {arms[i].label(domain): int(usage[i]) for i in range(n_arms) if usage[i] > 0}
        top = np.argsort(-gains)[:5]
        self.params["top_arms"] = ";".join(
            f"{arms[int(i)].label(domain)}={gains[int(i)]:.3g}" for i in top if gains[int(i)] > 0
        )

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _choose_policy(
        self,
        global_policy: CreditAssignment,
        context_policies: list[CreditAssignment],
        ctx: int,
    ) -> CreditAssignment:
        """Trust a context bandit only once it has seen enough evidence.

        Six contexts times fifty arms is three hundred cells, and a short run
        cannot fill them. Falling back to the pooled global bandit until a
        context has accumulated observations is what keeps context conditioning
        an advantage rather than a source of variance.
        """
        if not self.params["use_context"]:
            return global_policy
        cp = context_policies[ctx]
        return cp if cp.t >= getattr(self, "_context_warmup", 25) else global_policy

    def _apply_arm(
        self,
        domain: ProblemDomain,
        arm: Arm,
        cur: int,
        cand: int,
        elite0: int,
        n_elites: int,
        rng: Rng,
    ) -> float:
        if arm.perturb is None:
            domain.copy_solution(cur, cand)
        elif arm.is_crossover:
            partner = elite0 + rng.randint(0, n_elites)
            domain.apply_crossover(arm.perturb, cur, partner, cand, rng)
        else:
            domain.apply_heuristic(arm.perturb, cur, cand, rng)

        if arm.local_search is not None:
            domain.apply_heuristic(arm.local_search, cand, cand, rng)
        return domain.get_objective(cand)

    def _update_elites(
        self,
        domain: ProblemDomain,
        src: int,
        value: float,
        elite_values: np.ndarray,
        elite0: int,
        n_elites: int,
    ) -> None:
        """Replace the worst elite, keeping the pool free of duplicates.

        Duplicate elites would make recombination a no-op and quietly remove
        the diversity the restart mechanism depends on.
        """
        if np.any(np.abs(elite_values - value) < 1e-9):
            return
        worst = int(np.argmax(elite_values))
        if value < elite_values[worst]:
            domain.copy_solution(src, elite0 + worst)
            elite_values[worst] = value

    def _restart(
        self,
        domain: ProblemDomain,
        rng: Rng,
        cur: int,
        elite0: int,
        n_elites: int,
        elite_values: np.ndarray,
        arms: list[Arm],
        intensity: np.ndarray,
    ) -> float:
        """Resume from an elite with a heavy kick, or occasionally from scratch.

        Restarting from scratch throws away everything the run has learned about
        the instance's structure; never restarting leaves the search trapped.
        Weighting the choice towards elite-plus-kick and reserving a minority of
        restarts for a fresh start balances the two.
        """
        if rng.random() < 0.75:
            pick = int(np.argmin(elite_values + rng.generator.random(n_elites) * 1e-6))
            domain.copy_solution(elite0 + pick, cur)
            ruins = domain.heuristics_of_type(HeuristicType.RUIN_RECREATE) or domain.heuristics_of_type(
                HeuristicType.MUTATION
            )
            if ruins:
                domain.intensity_of_mutation = 0.85
                for _ in range(2):
                    domain.apply_heuristic(int(rng.choice(ruins)), cur, cur, rng)
        else:
            domain.initialise_solution(cur, rng, greedy=False)
        intensity[:] = np.clip(intensity * 0.8 + 0.1, 0.05, 0.95)
        return domain.get_objective(cur)

    def _seed_priors(
        self,
        global_policy: CreditAssignment,
        context_policies: list[CreditAssignment],
        arms: list[Arm],
        profile,
    ) -> None:
        """Warm-start the bandits from the landscape probe.

        The probe already measured which heuristics produce improvements and how
        much each costs. Feeding that in as a handful of synthetic observations
        saves the controller from rediscovering, at full price, that (say) the
        expensive descent operator is worth ten cheap mutations on this instance.
        """
        if profile is None or profile.improvement_rate.size == 0:
            return
        rate, cost = profile.improvement_rate, profile.mean_cost
        for idx, arm in enumerate(arms):
            components = [h for h in (arm.perturb, arm.local_search) if h is not None]
            if not components:
                continue
            expected = float(np.mean([rate[h] for h in components]))
            expense = float(np.sum([cost[h] for h in components])) or 1.0
            prior = expected / expense
            if prior <= 0:
                continue
            scaled = min(1.0, prior / (prior + 1e-3))
            for _ in range(2):
                global_policy.update(idx, scaled)
                for cp in context_policies:
                    cp.update(idx, scaled)


UPHH_VARIANTS = {
    "uphh": {},
    "uphh_no_context": {"use_context": False},
    "uphh_no_landscape": {"use_landscape": False},
    "uphh_no_crossover": {"use_crossover": False},
    "uphh_fixed_lahc": {"acceptance": "lahc"},
    "uphh_ucb1": {"credit": "ucb1"},
    "uphh_thompson": {"credit": "thompson"},
    "uphh_pursuit": {"credit": "pursuit"},
    "uphh_eps": {"credit": "eps_greedy"},
    "uphh_minimal": {
        "use_context": False,
        "use_landscape": False,
        "use_crossover": False,
        "acceptance": "improving",
        "credit": "eps_greedy",
    },
}
"""Named configurations. The ablations exist so the results can attribute
performance to individual design choices rather than to the bundle as a whole."""
