"""Credit assignment: bandit policies over the heuristic portfolio.

The unified algorithm has to answer one question thousands of times per run:
given everything observed so far, which operator should fire next? That is a
multi-armed bandit problem with two twists that rule out textbook solutions.

**The reward distribution is non-stationary.** An operator that was excellent
during the first descent is often useless once the search reaches a good local
optimum. A policy that averages over the whole run will keep firing it long
after it stopped paying. Every policy here therefore either discounts old
observations or tracks a moving average.

**Arms have wildly different costs.** A single bit flip and a full
variable-neighbourhood descent are both one "pull", but the descent can cost a
thousand times more. Rewarding raw improvement would make the expensive operator
look brilliant while it consumes the entire budget. All rewards passed to these
policies are therefore *improvement per unit of budget consumed*, computed by the
caller; the policies themselves stay cost-agnostic.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.rng import Rng

__all__ = [
    "CreditAssignment",
    "EpsilonGreedy",
    "UCB1",
    "DiscountedUCB",
    "ThompsonSampling",
    "AdaptivePursuit",
    "CREDIT_POLICIES",
]


class CreditAssignment:
    """Base policy: pick an arm, observe a reward, repeat."""

    name = "abstract"

    def __init__(self, n_arms: int, **params) -> None:
        self.n_arms = int(n_arms)
        self.params = params
        self.counts = np.zeros(self.n_arms)
        self.total_reward = np.zeros(self.n_arms)
        self.t = 0

    def select(self, rng: Rng, mask: np.ndarray | None = None) -> int:  # pragma: no cover
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        self.t += 1
        self.counts[arm] += 1
        self.total_reward[arm] += reward

    def _masked_argmax(self, values: np.ndarray, mask: np.ndarray | None, rng: Rng) -> int:
        if mask is not None:
            values = np.where(mask, values, -np.inf)
        best = float(np.max(values))
        ties = np.flatnonzero(values >= best - 1e-12)
        return int(ties[rng.randint(0, ties.size)])

    def snapshot(self) -> dict:
        """Per-arm usage and mean reward, for the post-run analysis."""
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(self.counts > 0, self.total_reward / np.maximum(self.counts, 1), 0.0)
        return {"counts": self.counts.copy(), "mean_reward": mean}


class EpsilonGreedy(CreditAssignment):
    """Exploit the best arm, explore uniformly with probability epsilon.

    Included as the simplest possible learner. If a more sophisticated policy
    cannot beat epsilon-greedy, that is worth knowing and worth reporting.
    """

    name = "eps_greedy"

    def __init__(self, n_arms: int, epsilon: float = 0.15, alpha: float = 0.1, **params) -> None:
        super().__init__(n_arms, epsilon=epsilon, alpha=alpha, **params)
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)
        self.estimate = np.zeros(self.n_arms)

    def select(self, rng: Rng, mask: np.ndarray | None = None) -> int:
        pool = np.flatnonzero(mask) if mask is not None else np.arange(self.n_arms)
        if pool.size == 0:
            pool = np.arange(self.n_arms)
        if rng.random() < self.epsilon:
            return int(pool[rng.randint(0, pool.size)])
        return self._masked_argmax(self.estimate, mask, rng)

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        # Exponential recency weighting: constant step size, so old evidence
        # decays geometrically and the estimate tracks a moving target.
        self.estimate[arm] += self.alpha * (reward - self.estimate[arm])


class UCB1(CreditAssignment):
    """Classic UCB1: mean reward plus an optimism bonus for under-tried arms."""

    name = "ucb1"

    def __init__(self, n_arms: int, c: float = 1.4, **params) -> None:
        super().__init__(n_arms, c=c, **params)
        self.c = float(c)

    def select(self, rng: Rng, mask: np.ndarray | None = None) -> int:
        untried = self.counts == 0
        if mask is not None:
            untried = untried & mask
        if untried.any():
            pool = np.flatnonzero(untried)
            return int(pool[rng.randint(0, pool.size)])
        mean = self.total_reward / np.maximum(self.counts, 1)
        bonus = self.c * np.sqrt(2.0 * math.log(max(2, self.t)) / np.maximum(self.counts, 1))
        return self._masked_argmax(mean + bonus, mask, rng)


class DiscountedUCB(CreditAssignment):
    """UCB1 with geometric discounting of past observations.

    The discount factor is the single most important knob in the whole
    controller. Too close to 1 and the policy freezes on whatever worked early;
    too small and it forgets faster than it can learn, collapsing to random
    selection. The default of 0.995 gives an effective memory of roughly 200
    pulls, which matches the timescale on which operator usefulness actually
    changes during a run.
    """

    name = "ducb"

    def __init__(self, n_arms: int, c: float = 1.0, gamma: float = 0.995, **params) -> None:
        super().__init__(n_arms, c=c, gamma=gamma, **params)
        self.c = float(c)
        self.gamma = float(gamma)
        self.d_counts = np.zeros(self.n_arms)
        self.d_reward = np.zeros(self.n_arms)

    def select(self, rng: Rng, mask: np.ndarray | None = None) -> int:
        untried = self.d_counts < 1e-9
        if mask is not None:
            untried = untried & mask
        if untried.any():
            pool = np.flatnonzero(untried)
            return int(pool[rng.randint(0, pool.size)])
        total = max(1e-9, float(self.d_counts.sum()))
        mean = self.d_reward / np.maximum(self.d_counts, 1e-9)
        bonus = self.c * np.sqrt(2.0 * math.log(total) / np.maximum(self.d_counts, 1e-9))
        return self._masked_argmax(mean + bonus, mask, rng)

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        self.d_counts *= self.gamma
        self.d_reward *= self.gamma
        self.d_counts[arm] += 1.0
        self.d_reward[arm] += reward


class ThompsonSampling(CreditAssignment):
    """Thompson sampling on a Beta posterior over normalised rewards.

    Rewards are squashed into ``[0, 1]`` by an adaptive scale before being
    treated as Bernoulli evidence. Probability matching explores more gracefully
    than a hard confidence bound when several operators are genuinely close in
    value, which is the common case once the search has settled.
    """

    name = "thompson"

    def __init__(self, n_arms: int, decay: float = 0.998, prior: float = 1.0, **params) -> None:
        super().__init__(n_arms, decay=decay, prior=prior, **params)
        self.decay = float(decay)
        self.alpha = np.full(self.n_arms, float(prior))
        self.beta = np.full(self.n_arms, float(prior))
        self._scale = 1e-9

    def select(self, rng: Rng, mask: np.ndarray | None = None) -> int:
        draws = rng.generator.beta(self.alpha, self.beta)
        return self._masked_argmax(draws, mask, rng)

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        self._scale = max(self._scale * 0.999, abs(reward), 1e-9)
        p = min(1.0, max(0.0, reward / self._scale))
        self.alpha *= self.decay
        self.beta *= self.decay
        self.alpha[arm] += p
        self.beta[arm] += 1.0 - p


class AdaptivePursuit(CreditAssignment):
    """Adaptive pursuit (Thierens, 2005): probabilities chase the current best.

    Selection probabilities move towards ``p_max`` for the leading arm and
    ``p_min`` for the rest, at a fixed learning rate. The floor on ``p_min``
    guarantees no operator is ever fully abandoned, which matters because an
    operator that is useless for the first 90 percent of a run is sometimes the
    only one capable of the final improvement.
    """

    name = "pursuit"

    def __init__(self, n_arms: int, beta: float = 0.1, p_min: float = 0.02, alpha: float = 0.2, **params) -> None:
        super().__init__(n_arms, beta=beta, p_min=p_min, alpha=alpha, **params)
        self.beta = float(beta)
        self.p_min = float(p_min)
        self.alpha = float(alpha)
        self.probs = np.full(self.n_arms, 1.0 / self.n_arms)
        self.quality = np.zeros(self.n_arms)
        self.p_max = 1.0 - (self.n_arms - 1) * self.p_min

    def select(self, rng: Rng, mask: np.ndarray | None = None) -> int:
        p = self.probs.copy()
        if mask is not None:
            p = np.where(mask, p, 0.0)
        s = p.sum()
        if s <= 0:
            pool = np.flatnonzero(mask) if mask is not None else np.arange(self.n_arms)
            return int(pool[rng.randint(0, pool.size)])
        return int(rng.generator.choice(self.n_arms, p=p / s))

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        self.quality[arm] += self.alpha * (reward - self.quality[arm])
        best = int(np.argmax(self.quality))
        target = np.full(self.n_arms, self.p_min)
        target[best] = self.p_max
        self.probs += self.beta * (target - self.probs)


CREDIT_POLICIES = {
    "eps_greedy": EpsilonGreedy,
    "ucb1": UCB1,
    "ducb": DiscountedUCB,
    "thompson": ThompsonSampling,
    "pursuit": AdaptivePursuit,
}
