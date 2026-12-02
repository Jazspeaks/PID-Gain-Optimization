"""Differential Evolution (DE/rand/1/bin)."""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult, lhs_sample


class DifferentialEvolution(BaseOptimizer):
    """Classic DE/rand/1/bin with binomial crossover and greedy selection."""

    name = "differential_evolution"
    is_stochastic = True
    family = "metaheuristic"

    def __init__(self, pop_size: int | None = None, F: float = 0.7, CR: float = 0.9):
        self.pop_size = pop_size
        self.F = F
        self.CR = CR

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        d = len(lower)
        ev = Evaluator(objective, lower, upper, budget)

        np_pop = min(self.pop_size or min(24, max(6, budget // 4)), budget)
        pop = lhs_sample(rng, np_pop, lower, upper)
        fit = np.array([ev(x) for x in pop], dtype=float)
        n_pop = len(pop)

        while ev.remaining > 0:
            for i in range(n_pop):
                if ev.remaining <= 0:
                    break
                idxs = [j for j in range(n_pop) if j != i]
                a, b, c = rng.choice(idxs, size=3, replace=False)
                mutant = pop[a] + self.F * (pop[b] - pop[c])
                cross = rng.random(d) < self.CR
                if not cross.any():
                    cross[rng.integers(0, d)] = True
                trial = np.where(cross, mutant, pop[i])
                trial = np.clip(trial, lower, upper)
                f_trial = ev(trial)
                if f_trial < fit[i]:
                    pop[i] = trial
                    fit[i] = f_trial

        return self._finalize(self.name, ev, t0, extra={"pop_size": n_pop})