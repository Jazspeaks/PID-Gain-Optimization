"""Shared infrastructure for all optimizers.

Every optimizer receives the same :class:`Evaluator`, which
* enforces the true-simulation evaluation budget (a hard cap),
* clips candidate gains to the search box,
* records the full evaluation history (for dataset generation and plots).

The budget counts *true plant simulations* only.  Surrogate-model predictions
(Bayesian optimisation, RF, neural network) and metaheuristic bookkeeping are
free; this guarantees a fair comparison of "number of real simulations".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


class BudgetExhausted(RuntimeError):
    """Raised if an optimizer attempts to exceed its evaluation budget."""


@dataclass
class OptimizeResult:
    """Outcome of one optimisation run."""

    name: str
    best_x: np.ndarray
    best_f: float
    history_x: list[np.ndarray]
    history_f: list[float]
    n_evals: int
    runtime: float
    surrogate_time: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def convergence(self) -> np.ndarray:
        """Running-best objective value after each evaluation."""
        f = np.asarray(self.history_f, dtype=float)
        return np.minimum.accumulate(f)


class Evaluator:
    """Budget-enforcing wrapper around the true (simulation) objective."""

    def __init__(self, func, lower: np.ndarray, upper: np.ndarray, budget: int):
        self.func = func
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.budget = int(budget)
        self.xs: list[np.ndarray] = []
        self.fs: list[float] = []
        self.n = 0

    def __call__(self, x) -> float:
        if self.n >= self.budget:
            raise BudgetExhausted(
                f"Budget of {self.budget} evaluations already exhausted.")
        x = np.clip(np.asarray(x, dtype=float), self.lower, self.upper)
        f = float(self.func(x))
        self.xs.append(x.copy())
        self.fs.append(f)
        self.n += 1
        return f

    @property
    def remaining(self) -> int:
        return self.budget - self.n

    def best(self) -> tuple[np.ndarray, float]:
        if not self.fs:
            raise RuntimeError("No evaluations recorded.")
        i = int(np.argmin(self.fs))
        return self.xs[i], self.fs[i]


class BaseOptimizer:
    """Abstract optimizer interface."""

    name: str = "base"
    is_stochastic: bool = True
    is_ml: bool = False          # machine-learning / surrogate based
    family: str = "metaheuristic"

    def optimize(self, objective, lower: np.ndarray, upper: np.ndarray,
                 budget: int, seed: int) -> OptimizeResult:  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------------
    def _finalize(self, name: str, ev: Evaluator, t0: float,
                  surrogate_time: float = 0.0, extra: dict | None = None) -> OptimizeResult:
        bx, bf = ev.best()
        return OptimizeResult(
            name=name, best_x=bx, best_f=float(bf),
            history_x=list(ev.xs), history_f=list(ev.fs),
            n_evals=ev.n, runtime=time.perf_counter() - t0,
            surrogate_time=surrogate_time, extra=extra or {},
        )


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------
def lhs_sample(rng: np.random.Generator, n: int,
               lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Latin-hypercube sample of *n* points in the box [lower, upper]."""
    from scipy.stats import qmc
    n = max(1, int(n))
    sampler = qmc.LatinHypercube(d=len(lower), seed=int(rng.integers(0, 2**31 - 1)))
    u = sampler.random(n)
    return lower + u * (upper - lower)


def uniform_sample(rng: np.random.Generator, n: int,
                   lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    n = max(1, int(n))
    return lower + rng.random((n, len(lower))) * (upper - lower)