"""Particle Swarm Optimization (global-best, inertia-weight)."""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult, lhs_sample


class ParticleSwarm(BaseOptimizer):
    """Global-best PSO with linearly decreasing inertia weight.

    Standard velocity update:
        v <- w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
        x <- x + v
    with velocity clamping and box constraints.
    """

    name = "particle_swarm"
    is_stochastic = True
    family = "metaheuristic"

    def __init__(self, swarm_size: int | None = None, c1: float = 1.6, c2: float = 1.6,
                 w_start: float = 0.9, w_end: float = 0.4, v_max_frac: float = 0.2):
        self.swarm_size = swarm_size
        self.c1 = c1
        self.c2 = c2
        self.w_start = w_start
        self.w_end = w_end
        self.v_max_frac = v_max_frac

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        span = upper - lower
        ev = Evaluator(objective, lower, upper, budget)

        n = min(self.swarm_size or min(24, max(6, budget // 5)), budget)
        x = lhs_sample(rng, n, lower, upper)
        v = (rng.random((n, len(lower))) - 0.5) * 2 * self.v_max_frac * span
        v_max = self.v_max_frac * span

        pbest = x.copy()
        pbest_f = np.full(n, np.inf)
        gbest = x[0].copy()
        gbest_f = np.inf

        # initial evaluation
        for i in range(n):
            f = ev(x[i])
            pbest_f[i] = f
            if f < gbest_f:
                gbest_f, gbest = f, x[i].copy()

        # iterate; total evals bounded by budget
        max_iters = max(1, (budget - n) // n + 2)
        for it in range(max_iters):
            if ev.remaining <= 0:
                break
            w = self.w_start + (self.w_end - self.w_start) * it / max(1, max_iters - 1)
            r1 = rng.random((n, len(lower)))
            r2 = rng.random((n, len(lower)))
            v = (w * v + self.c1 * r1 * (pbest - x) + self.c2 * r2 * (gbest - x))
            v = np.clip(v, -v_max, v_max)
            x = np.clip(x + v, lower, upper)
            for i in range(n):
                if ev.remaining <= 0:
                    break
                f = ev(x[i])
                if f < pbest_f[i]:
                    pbest_f[i] = f
                    pbest[i] = x[i].copy()
                    if f < gbest_f:
                        gbest_f, gbest = f, x[i].copy()

        return self._finalize(self.name, ev, t0, extra={"swarm_size": n})