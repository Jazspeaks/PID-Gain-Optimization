"""Grid search baseline with deterministic local refinement.

A full 3-D factorial grid of ``n_per_dim = floor(budget**(1/3))`` points per
dimension is evaluated first (``n^3 <= budget`` points).  Any remaining budget
is spent on a deterministic *local zoom*: a 2x2x2 grid is laid around the
current best point at successively finer spacing.  The procedure is fully
deterministic (seed-independent), so all random seeds yield the identical grid
result -- a useful contrast to stochastic optimizers.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult


class GridSearch(BaseOptimizer):
    name = "grid_search"
    is_stochastic = False
    family = "conventional"

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        t0 = time.perf_counter()
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        d = len(lower)
        ev = Evaluator(objective, lower, upper, budget)

        n_per_dim = max(1, int(np.floor(budget ** (1.0 / d))))
        while n_per_dim ** d > budget and n_per_dim > 1:
            n_per_dim -= 1

        if n_per_dim == 1:
            levels = [0.5 * (lower + upper)]
        else:
            levels = [np.linspace(lower[i], upper[i], n_per_dim) for i in range(d)]

        spacing = [(upper[i] - lower[i]) / max(1, n_per_dim - 1) for i in range(d)]

        for combo in itertools.product(*levels):
            if ev.remaining <= 0:
                break
            ev(np.array(combo, dtype=float))

        # deterministic local zoom to exhaust any remaining budget
        zoom = 1
        while ev.remaining > 0:
            bx, _ = ev.best()
            step = np.array(spacing) / (2 ** (zoom + 1))
            offsets = list(itertools.product([-1, 1], repeat=d))
            for off in offsets:
                if ev.remaining <= 0:
                    break
                cand = np.clip(bx + np.array(off) * step, lower, upper)
                ev(cand)
            zoom += 1
            if zoom > 40:  # safety guard
                break

        return self._finalize(self.name, ev, t0,
                              extra={"n_per_dim": n_per_dim})