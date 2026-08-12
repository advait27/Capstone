"""colimits: where are the limits of state-of-the-art combinatorial optimisation?

A reproducible study across ten combinatorial optimisation problems in four
families, comparing domain-specific state-of-the-art algorithms against a single
unified hyper-heuristic that solves all ten through a strict domain barrier.
"""

from .core.budget import Budget
from .core.domain import HeuristicType, ProblemDomain
from .core.rng import Rng

__version__ = "0.1.0"

__all__ = ["Budget", "ProblemDomain", "HeuristicType", "Rng", "__version__"]
