"""Random search baseline (i.i.d. uniform sampling in the gain box)."""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult, uniform_sample


class RandomSearch(BaseOptimizer):
    """Pure random search: draw *budget* i.i.d. uniform gain triples."""

    name = "random_search"
    is_stochastic = True
    family = "conventional"

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        ev = Evaluator(objective, lower, upper, budget)
        while ev.remaining > 0:
            x = uniform_sample(rng, 1, lower, upper)[0]
            ev(x)
        return self._finalize(self.name, ev, t0)