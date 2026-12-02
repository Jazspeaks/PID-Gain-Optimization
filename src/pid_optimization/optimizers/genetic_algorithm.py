"""Genetic Algorithm (real-coded, tournament selection, elitism)."""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult, lhs_sample


class GeneticAlgorithm(BaseOptimizer):
    """Real-coded GA with BLX-alpha crossover, Gaussian mutation and elitism.

    Parameters
    ----------
    pop_size : population size (auto-selected from budget if None).
    crossover_rate, mutation_rate, eta_mutation : genetic operator settings.
    tournament_size : selection pressure.
    elitism_fraction : fraction of best individuals copied unchanged.
    """

    name = "genetic_algorithm"
    is_stochastic = True
    family = "metaheuristic"

    def __init__(self, pop_size: int | None = None, crossover_rate: float = 0.9,
                 mutation_rate: float = 0.2, eta_mutation: float = 0.2,
                 tournament_size: int = 3, elitism_fraction: float = 0.1,
                 blx_alpha: float = 0.5):
        self.pop_size = pop_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.eta_mutation = eta_mutation
        self.tournament_size = tournament_size
        self.elitism_fraction = elitism_fraction
        self.blx_alpha = blx_alpha

    def _tournament(self, pop, fit, rng):
        idx = rng.integers(0, len(pop), size=self.tournament_size)
        best = idx[np.argmin([fit[i] for i in idx])]
        return pop[best]

    def _crossover(self, p1, p2, lower, upper, rng):
        c1, c2 = p1.copy(), p2.copy()
        if rng.random() < self.crossover_rate:
            for j in range(len(p1)):
                if rng.random() < 0.5:
                    lo, hi = min(p1[j], p2[j]), max(p1[j], p2[j])
                    diff = hi - lo
                    a_lo = lo - self.blx_alpha * diff
                    a_hi = hi + self.blx_alpha * diff
                    c1[j] = rng.uniform(a_lo, a_hi)
                    c2[j] = rng.uniform(a_lo, a_hi)
        return c1, c2

    def _mutate(self, x, lower, upper, rng):
        y = x.copy()
        span = upper - lower
        for j in range(len(y)):
            if rng.random() < self.mutation_rate:
                y[j] += self.eta_mutation * span[j] * rng.standard_normal()
        return np.clip(y, lower, upper)

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        ev = Evaluator(objective, lower, upper, budget)

        pop_size = self.pop_size or min(24, max(6, budget // 5))
        pop_size = min(pop_size, budget)

        pop = list(lhs_sample(rng, pop_size, lower, upper))
        fit = [ev(x) for x in pop]

        n_elite = max(1, int(round(self.elitism_fraction * pop_size)))

        while ev.remaining > 0:
            order = np.argsort(fit)
            new_pop = [pop[i].copy() for i in order[:n_elite]]
            new_fit = [fit[i] for i in order[:n_elite]]
            while len(new_pop) < pop_size and ev.remaining > 0:
                p1 = self._tournament(pop, fit, rng)
                p2 = self._tournament(pop, fit, rng)
                c1, c2 = self._crossover(p1, p2, lower, upper, rng)
                c1 = self._mutate(c1, lower, upper, rng)
                f1 = ev(c1)
                new_pop.append(c1)
                new_fit.append(f1)
                if len(new_pop) < pop_size and ev.remaining > 0:
                    c2 = self._mutate(c2, lower, upper, rng)
                    f2 = ev(c2)
                    new_pop.append(c2)
                    new_fit.append(f2)
            # if generation incomplete due to budget, still adopt evaluated kids
            pop, fit = new_pop, new_fit
            if ev.remaining <= 0:
                break

        return self._finalize(self.name, ev, t0, extra={"pop_size": pop_size})