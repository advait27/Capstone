"""The baseline metaheuristic portfolio.

Seven algorithms, each the standard representative of its family, all
implemented against the domain barrier so that they can be run on all ten
problems without modification. Running the *same* metaheuristic across every
domain is what allows a statement like "simulated annealing degrades on the QAP
but not on max-cut" to mean something; if each domain had a bespoke annealer,
the comparison would confound algorithm with implementation.

Where a family has a clear domain-specific champion in the literature, that
champion is the version implemented here. Iterated greedy, for instance, is not
a generic choice: it is the reigning approach for the permutation flow shop, and
including it means the flow-shop column of the results table is a real
state-of-the-art comparison rather than a straw man.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.budget import Budget
from ..core.domain import HeuristicType, ProblemDomain
from ..core.rng import Rng
from .base import Solver

__all__ = [
    "RandomSearch",
    "HillClimber",
    "SimulatedAnnealing",
    "TabuSearch",
    "IteratedLocalSearch",
    "IteratedGreedy",
    "GeneticAlgorithm",
    "GRASP",
    "ALNS",
    "BASELINE_SOLVERS",
]


# ----------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------


def _pick(domain: ProblemDomain, kind: HeuristicType, rng: Rng, fallback: HeuristicType | None = None) -> int:
    pool = domain.heuristics_of_type(kind)
    if not pool and fallback is not None:
        pool = domain.heuristics_of_type(fallback)
    if not pool:
        pool = list(range(domain.n_heuristics()))
    return int(rng.choice(pool))


def _all_local_search(domain: ProblemDomain) -> list[int]:
    return domain.heuristics_of_type(HeuristicType.LOCAL_SEARCH) or list(range(domain.n_heuristics()))


# ----------------------------------------------------------------------
# random search
# ----------------------------------------------------------------------


class RandomSearch(Solver):
    """Uniform random sampling. The control condition.

    Every other result in the study is only interesting insofar as it beats this.
    On several of the harder domains at large sizes, some published-quality
    metaheuristics do not beat it by as much as one would hope, and saying so is
    part of the point.
    """

    name = "random"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(2)
        while not budget.exhausted:
            value = domain.initialise_solution(0, rng, greedy=False)
            self._record(value, domain.get_solution(0), budget)


# ----------------------------------------------------------------------
# hill climbing
# ----------------------------------------------------------------------


class HillClimber(Solver):
    """Repeated local search from fresh random starts (multi-start descent)."""

    name = "hillclimb"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(2)
        domain.depth_of_search = float(self.params.get("depth", 0.6))
        ls = _all_local_search(domain)
        while not budget.exhausted:
            domain.initialise_solution(0, rng, greedy=self._greedy_start)
            prev = float("inf")
            while not budget.exhausted:
                for h in ls:
                    domain.apply_heuristic(h, 0, 0, rng)
                    if budget.exhausted:
                        break
                cur = domain.get_objective(0)
                self._record(cur, domain.get_solution(0), budget)
                if cur > prev - 1e-10:
                    break
                prev = cur


# ----------------------------------------------------------------------
# simulated annealing
# ----------------------------------------------------------------------


class SimulatedAnnealing(Solver):
    """Geometric-cooling simulated annealing over the mutation portfolio.

    The initial temperature is calibrated from a short random walk rather than
    fixed, because the objective scales of the ten domains differ by six orders
    of magnitude and a hard-coded temperature would silently turn the annealer
    into either a random walk or a hill climber depending on the domain.
    """

    name = "sa"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(3)
        domain.initialise_solution(0, rng, greedy=self._greedy_start)
        domain.copy_solution(0, 1)
        cur = domain.get_objective(0)
        self._record(cur, domain.get_solution(0), budget)

        t0 = self._calibrate(domain, budget, rng, cur)
        t_end = t0 * float(self.params.get("final_ratio", 1e-3))
        muts = domain.heuristics_of_type(HeuristicType.MUTATION) or list(range(domain.n_heuristics()))
        ls = _all_local_search(domain)
        ls_every = int(self.params.get("ls_every", 50))
        step = 0

        while not budget.exhausted:
            frac = budget.fraction_used
            temp = max(1e-12, t0 * (t_end / t0) ** frac)
            domain.intensity_of_mutation = 0.05 + 0.45 * (1.0 - frac)

            h = int(rng.choice(muts))
            cand = domain.apply_heuristic(h, 0, 1, rng)
            step += 1
            if step % ls_every == 0 and ls:
                cand = domain.apply_heuristic(int(rng.choice(ls)), 1, 1, rng)

            delta = cand - cur
            if delta <= 0 or rng.random() < math.exp(-delta / temp):
                domain.copy_solution(1, 0)
                cur = cand
                self._record(cur, domain.get_solution(0), budget)

    def _calibrate(self, domain: ProblemDomain, budget: Budget, rng: Rng, cur: float) -> float:
        """Set T0 so that roughly half of uphill moves are accepted initially."""
        muts = domain.heuristics_of_type(HeuristicType.MUTATION) or list(range(domain.n_heuristics()))
        deltas: list[float] = []
        for _ in range(30):
            if budget.exhausted:
                break
            val = domain.apply_heuristic(int(rng.choice(muts)), 0, 2, rng)
            d = abs(val - cur)
            if d > 0:
                deltas.append(d)
        if not deltas:
            return max(1.0, abs(cur) * 0.01)
        return float(np.mean(deltas)) / math.log(1 / 0.5)


# ----------------------------------------------------------------------
# tabu search
# ----------------------------------------------------------------------


class TabuSearch(Solver):
    """Tabu search over the heuristic portfolio, with objective-value memory.

    A classical tabu list forbids specific *move attributes*, which requires
    knowing what a move looks like -- exactly the knowledge the barrier hides.
    The barrier-compatible substitute used here forbids returning to recently
    visited objective values, together with a short-term ban on heuristics that
    have just failed. It is weaker than a domain-specific tabu list, and the size
    of that weakness is one of the study's measurements rather than something to
    be hidden.
    """

    name = "tabu"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(3)
        domain.initialise_solution(0, rng, greedy=self._greedy_start)
        cur = domain.get_objective(0)
        self._record(cur, domain.get_solution(0), budget)

        n_h = domain.n_heuristics()
        tenure = int(self.params.get("tenure", 8))
        tabu_until = np.zeros(n_h, dtype=np.int64)
        recent: dict[int, int] = {}
        recent_span = int(self.params.get("value_memory", 40))
        it = 0
        domain.depth_of_search = 0.5

        while not budget.exhausted:
            it += 1
            candidates = [h for h in range(n_h) if tabu_until[h] <= it]
            if not candidates:
                candidates = list(range(n_h))

            best_val, best_h = float("inf"), candidates[0]
            width = int(self.params.get("sample_width", 5))
            if len(candidates) <= width:
                sample = list(candidates)
            else:
                sample = [candidates[int(i)] for i in rng.sample(len(candidates), width)]
            for h in sample:
                val = domain.apply_heuristic(h, 0, 2, rng)
                key = int(val * 1e6)
                aspiration = val < self._best - 1e-12
                if recent.get(key, -1) > it - recent_span and not aspiration:
                    continue
                if val < best_val:
                    best_val, best_h = val, h
                if budget.exhausted:
                    break

            if best_val == float("inf"):
                best_h = int(rng.choice(candidates))
                best_val = domain.apply_heuristic(best_h, 0, 2, rng)

            domain.apply_heuristic(best_h, 0, 0, rng)
            cur = domain.get_objective(0)
            recent[int(cur * 1e6)] = it
            if cur > best_val + 1e-12:
                tabu_until[best_h] = it + tenure
            self._record(cur, domain.get_solution(0), budget)


# ----------------------------------------------------------------------
# iterated local search
# ----------------------------------------------------------------------


class IteratedLocalSearch(Solver):
    """Perturb, descend, accept-if-better, with adaptive perturbation strength.

    Growing the perturbation while the search is stuck and resetting it on any
    improvement is the single most reliable enhancement to textbook ILS, and it
    removes the main free parameter that would otherwise need tuning per domain.
    """

    name = "ils"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(3)
        domain.initialise_solution(0, rng, greedy=self._greedy_start)
        domain.depth_of_search = float(self.params.get("depth", 0.5))
        ls = _all_local_search(domain)
        perturb = domain.heuristics_of_type(HeuristicType.RUIN_RECREATE) or domain.heuristics_of_type(
            HeuristicType.MUTATION
        )
        if not perturb:
            perturb = list(range(domain.n_heuristics()))

        for h in ls:
            domain.apply_heuristic(h, 0, 0, rng)
        cur = domain.get_objective(0)
        self._record(cur, domain.get_solution(0), budget)

        stall = 0
        while not budget.exhausted:
            domain.intensity_of_mutation = min(0.9, 0.1 + 0.05 * stall)
            domain.apply_heuristic(int(rng.choice(perturb)), 0, 1, rng)
            for h in ls:
                domain.apply_heuristic(h, 1, 1, rng)
                if budget.exhausted:
                    break
            cand = domain.get_objective(1)
            if cand < cur - 1e-12:
                domain.copy_solution(1, 0)
                cur = cand
                stall = 0
                self._record(cur, domain.get_solution(0), budget)
            else:
                stall += 1
                if stall > int(self.params.get("restart_after", 60)):
                    domain.initialise_solution(0, rng, greedy=False)
                    cur = domain.get_objective(0)
                    stall = 0


# ----------------------------------------------------------------------
# iterated greedy
# ----------------------------------------------------------------------


class IteratedGreedy(Solver):
    """Destruction-construction with a Metropolis-style acceptance threshold.

    The reference method for the permutation flow shop (Ruiz and Stutzle, 2007)
    and a strong general performer. It differs from ILS mainly in committing
    exclusively to ruin-and-recreate perturbation and in accepting slightly worse
    solutions via a constant temperature derived from the instance scale.
    """

    name = "ig"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(3)
        domain.initialise_solution(0, rng, greedy=self._greedy_start)
        domain.depth_of_search = float(self.params.get("depth", 0.4))
        ruin = domain.heuristics_of_type(HeuristicType.RUIN_RECREATE)
        if not ruin:
            ruin = domain.heuristics_of_type(HeuristicType.MUTATION) or list(range(domain.n_heuristics()))
        ls = _all_local_search(domain)

        for h in ls:
            domain.apply_heuristic(h, 0, 0, rng)
        cur = domain.get_objective(0)
        self._record(cur, domain.get_solution(0), budget)
        temperature = abs(cur) * float(self.params.get("temp_factor", 0.005)) + 1e-9
        domain.intensity_of_mutation = float(self.params.get("intensity", 0.25))

        while not budget.exhausted:
            domain.apply_heuristic(int(rng.choice(ruin)), 0, 1, rng)
            for h in ls:
                domain.apply_heuristic(h, 1, 1, rng)
                if budget.exhausted:
                    break
            cand = domain.get_objective(1)
            if cand < cur - 1e-12 or rng.random() < math.exp(-(cand - cur) / temperature):
                domain.copy_solution(1, 0)
                cur = cand
                self._record(cur, domain.get_solution(0), budget)


# ----------------------------------------------------------------------
# genetic algorithm
# ----------------------------------------------------------------------


class GeneticAlgorithm(Solver):
    """Steady-state GA: tournament selection, crossover, mutation, memetic descent.

    Steady state rather than generational because the budget is wall-clock
    bounded and a generational GA spends most of a short budget on its first few
    generations. The optional local-search step after reproduction makes it a
    memetic algorithm, which is what any competitive GA for combinatorial
    problems actually is.
    """

    name = "ga"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        pop_size = int(self.params.get("population", 24))
        domain.set_memory_size(pop_size + 3)
        child, tmp = pop_size, pop_size + 1

        fitness = np.empty(pop_size)
        for i in range(pop_size):
            greedy = self._greedy_start and i == 0
            fitness[i] = domain.initialise_solution(i, rng, greedy=greedy)
            self._record(fitness[i], domain.get_solution(i), budget)
            if budget.exhausted:
                return

        xovers = domain.heuristics_of_type(HeuristicType.CROSSOVER)
        muts = domain.heuristics_of_type(HeuristicType.MUTATION) or list(range(domain.n_heuristics()))
        ls = _all_local_search(domain)
        domain.depth_of_search = float(self.params.get("depth", 0.25))
        mut_rate = float(self.params.get("mutation_rate", 0.6))
        ls_rate = float(self.params.get("ls_rate", 0.3))

        def tournament() -> int:
            a, b = rng.two_distinct(pop_size)
            return a if fitness[a] <= fitness[b] else b

        while not budget.exhausted:
            p1, p2 = tournament(), tournament()
            if xovers:
                domain.apply_crossover(int(rng.choice(xovers)), p1, p2, child, rng)
            else:
                domain.copy_solution(p1, child)
            if rng.random() < mut_rate:
                domain.intensity_of_mutation = 0.1 + 0.3 * rng.random()
                domain.apply_heuristic(int(rng.choice(muts)), child, child, rng)
            if ls and rng.random() < ls_rate:
                domain.apply_heuristic(int(rng.choice(ls)), child, child, rng)

            value = domain.get_objective(child)
            worst = int(np.argmax(fitness))
            if value < fitness[worst]:
                domain.copy_solution(child, worst)
                fitness[worst] = value
                self._record(value, domain.get_solution(worst), budget)


# ----------------------------------------------------------------------
# GRASP
# ----------------------------------------------------------------------


class GRASP(Solver):
    """Greedy randomised adaptive search: randomised construction plus descent.

    The construction phase uses the domain's greedy start followed by a small
    randomising kick, which is the barrier-compatible equivalent of a restricted
    candidate list. Path relinking is deliberately omitted: it needs a distance
    measure between solutions, and defining one would require reaching through
    the barrier.
    """

    name = "grasp"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(3)
        ls = _all_local_search(domain)
        muts = domain.heuristics_of_type(HeuristicType.MUTATION) or list(range(domain.n_heuristics()))
        domain.depth_of_search = float(self.params.get("depth", 0.7))
        alpha = float(self.params.get("alpha", 0.3))

        while not budget.exhausted:
            domain.initialise_solution(0, rng, greedy=True)
            domain.intensity_of_mutation = alpha
            for _ in range(int(self.params.get("kicks", 2))):
                domain.apply_heuristic(int(rng.choice(muts)), 0, 0, rng)
            prev = float("inf")
            while not budget.exhausted:
                for h in ls:
                    domain.apply_heuristic(h, 0, 0, rng)
                    if budget.exhausted:
                        break
                cur = domain.get_objective(0)
                self._record(cur, domain.get_solution(0), budget)
                if cur > prev - 1e-10:
                    break
                prev = cur


# ----------------------------------------------------------------------
# ALNS
# ----------------------------------------------------------------------


class ALNS(Solver):
    """Adaptive large neighbourhood search (Ropke and Pisinger, 2006).

    Destroy-and-repair operators are scored by the quality of the outcomes they
    produce and selected in proportion to those scores, with the weights decayed
    each segment so the algorithm can change its mind as the search progresses.
    This is the closest classical relative of the unified hyper-heuristic, and it
    is included precisely so that the novel method has to beat a strong adaptive
    competitor rather than only static ones.
    """

    name = "alns"

    def _run(self, domain: ProblemDomain, budget: Budget, rng: Rng) -> None:
        domain.set_memory_size(3)
        domain.initialise_solution(0, rng, greedy=self._greedy_start)
        cur = domain.get_objective(0)
        self._record(cur, domain.get_solution(0), budget)

        pool = domain.heuristics_of_type(HeuristicType.RUIN_RECREATE) + domain.heuristics_of_type(
            HeuristicType.MUTATION
        )
        if not pool:
            pool = list(range(domain.n_heuristics()))
        ls = _all_local_search(domain)

        weights = np.ones(len(pool))
        scores = np.zeros(len(pool))
        used = np.zeros(len(pool))
        decay = float(self.params.get("decay", 0.8))
        segment = int(self.params.get("segment", 50))
        sigma = (float(self.params.get("s_best", 20.0)), 8.0, 2.0)
        temperature = abs(cur) * 0.01 + 1e-9
        domain.depth_of_search = 0.35
        it = 0

        while not budget.exhausted:
            it += 1
            probs = weights / weights.sum()
            k = int(rng.generator.choice(len(pool), p=probs))
            domain.intensity_of_mutation = 0.1 + 0.4 * rng.random()
            domain.apply_heuristic(pool[k], 0, 1, rng)
            if ls:
                domain.apply_heuristic(int(rng.choice(ls)), 1, 1, rng)
            cand = domain.get_objective(1)
            used[k] += 1

            if cand < self._best - 1e-12:
                scores[k] += sigma[0]
            elif cand < cur - 1e-12:
                scores[k] += sigma[1]

            accept = cand < cur - 1e-12 or rng.random() < math.exp(-(cand - cur) / max(temperature, 1e-12))
            if accept:
                if cand >= cur - 1e-12:
                    scores[k] += sigma[2]
                domain.copy_solution(1, 0)
                cur = cand
                self._record(cur, domain.get_solution(0), budget)

            temperature *= float(self.params.get("cooling", 0.99975))
            if it % segment == 0:
                active = used > 0
                weights[active] = decay * weights[active] + (1 - decay) * (scores[active] / used[active])
                weights[:] = np.maximum(weights, 1e-3)
                scores[:] = 0.0
                used[:] = 0.0


BASELINE_SOLVERS = {
    "random": RandomSearch,
    "hillclimb": HillClimber,
    "sa": SimulatedAnnealing,
    "tabu": TabuSearch,
    "ils": IteratedLocalSearch,
    "ig": IteratedGreedy,
    "ga": GeneticAlgorithm,
    "grasp": GRASP,
    "alns": ALNS,
}
