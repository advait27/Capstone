"""Seeded random number generation.

Every stochastic decision in the codebase flows through a ``Rng`` created from an
explicit integer seed. Reproducibility is a hard requirement of the study: a
result that cannot be regenerated bit-for-bit cannot be used to make a claim
about where an algorithm's limits lie.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Rng", "make_rng", "spawn_seeds"]


class Rng:
    """Thin, explicit wrapper over :class:`numpy.random.Generator`.

    The wrapper exists so that the operator library depends on a small, stable
    surface (``randint``, ``choice``, ``random``, ``shuffle``, ``sample``)
    rather than on the full numpy Generator API. That keeps the low-level
    heuristics easy to audit and makes it trivial to swap the backend if a
    faster generator is ever needed.
    """

    __slots__ = ("_g", "seed")

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self._g = np.random.default_rng(self.seed)

    @property
    def generator(self) -> np.random.Generator:
        return self._g

    def random(self) -> float:
        """Uniform float in ``[0, 1)``."""
        return float(self._g.random())

    def randint(self, low: int, high: int) -> int:
        """Uniform integer in ``[low, high)``."""
        return int(self._g.integers(low, high))

    def randints(self, low: int, high: int, size: int) -> np.ndarray:
        return self._g.integers(low, high, size=size)

    def choice(self, seq):
        """Uniformly pick one element of a sequence."""
        return seq[int(self._g.integers(0, len(seq)))]

    def sample(self, n: int, k: int) -> np.ndarray:
        """``k`` distinct indices drawn from ``range(n)`` without replacement."""
        k = min(k, n)
        return self._g.choice(n, size=k, replace=False)

    def shuffle(self, arr: np.ndarray) -> None:
        self._g.shuffle(arr)

    def permutation(self, n: int) -> np.ndarray:
        return self._g.permutation(n)

    def normal(self, loc: float = 0.0, scale: float = 1.0) -> float:
        return float(self._g.normal(loc, scale))

    def beta(self, a: float, b: float) -> float:
        return float(self._g.beta(a, b))

    def two_distinct(self, n: int) -> tuple[int, int]:
        """Two distinct indices from ``range(n)``; requires ``n >= 2``."""
        i = int(self._g.integers(0, n))
        j = int(self._g.integers(0, n - 1))
        if j >= i:
            j += 1
        return i, j

    def spawn(self, stream: int) -> "Rng":
        """Derive an independent child generator, deterministically."""
        return Rng(int(np.random.SeedSequence([self.seed, stream]).generate_state(1)[0]))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Rng(seed={self.seed})"


def make_rng(seed: int) -> Rng:
    return Rng(seed)


def spawn_seeds(base_seed: int, count: int) -> list[int]:
    """Derive ``count`` well-separated seeds from one base seed.

    Used to give each (algorithm, instance, repetition) cell its own stream
    without correlating the streams, which would bias variance estimates.
    """
    ss = np.random.SeedSequence(base_seed)
    return [int(s.generate_state(1)[0]) for s in ss.spawn(count)]
