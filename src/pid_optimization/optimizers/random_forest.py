"""Random-Forest surrogate-assisted optimisation.

A RandomForestRegressor is trained on all true (gains -> objective) evaluations.
New candidates are proposed by minimising a lower-confidence-bound (LCB)
acquisition ``mu - kappa*std`` on a dense random pool, where the predictive
standard deviation is the spread across the forest's trees.  Candidates are
evaluated in small batches on the true plant; only true simulations count toward
the budget.  Forest fitting time is reported separately as surrogate time.
"""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult, lhs_sample, uniform_sample


class RandomForestOptimizer(BaseOptimizer):
    name = "random_forest"
    is_stochastic = True
    is_ml = True
    family = "surrogate"

    def __init__(self, n_init: int | None = None, n_candidates: int = 2000,
                 n_estimators: int = 80, kappa: float = 1.5, batch_size: int = 5):
        self.n_init = n_init
        self.n_candidates = n_candidates
        self.n_estimators = n_estimators
        self.kappa = kappa
        self.batch_size = batch_size

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        from sklearn.ensemble import RandomForestRegressor

        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        ev = Evaluator(objective, lower, upper, budget)
        surrogate_time = 0.0

        n_init = min(self.n_init or max(8, budget // 4), budget)
        X = list(lhs_sample(rng, n_init, lower, upper))
        y = [ev(x) for x in X]

        while ev.remaining > 0:
            Xa = np.asarray(X)
            ya = np.asarray(y, float)
            ts = time.perf_counter()
            rf = RandomForestRegressor(
                n_estimators=self.n_estimators, random_state=int(rng.integers(0, 2**31 - 1)),
                n_jobs=-1, min_samples_leaf=1)
            rf.fit(Xa, ya)
            cand = uniform_sample(rng, self.n_candidates, lower, upper)
            tree_preds = np.array([t.predict(cand) for t in rf.estimators_])
            mu = tree_preds.mean(axis=0)
            std = tree_preds.std(axis=0)
            surrogate_time += time.perf_counter() - ts

            lcb = mu - self.kappa * std
            order = np.argsort(lcb)
            batch = min(self.batch_size, ev.remaining)
            picked = order[:batch]
            for j in picked:
                if ev.remaining <= 0:
                    break
                f = ev(cand[j])
                X.append(cand[j])
                y.append(f)

        return self._finalize(self.name, ev, t0, surrogate_time=surrogate_time,
                              extra={"n_init": n_init, "n_estimators": self.n_estimators})