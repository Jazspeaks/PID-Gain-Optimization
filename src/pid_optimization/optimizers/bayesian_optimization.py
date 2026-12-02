"""Bayesian Optimisation using Gaussian-Process regression and Expected Improvement.

Implements a self-contained GP-BO with scikit-learn's GaussianProcessRegressor
(Matern 5/2 kernel), which is a maintained, well-tested substitute for the
scikit-optimize package (unmaintained on recent NumPy/Python).  Acquisition is
the analytic Expected Improvement (EI) under minimisation, maximised over a
dense random candidate pool.  Only true simulations are counted toward the
budget; GP fitting and EI maximisation are free (reported as surrogate time).
"""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult, lhs_sample, uniform_sample


def _expected_improvement(mu: np.ndarray, sigma: np.ndarray, best: float,
                          xi: float = 0.01) -> np.ndarray:
    from scipy.stats import norm
    sigma = np.maximum(sigma, 1e-12)
    imp = best - mu - xi
    z = imp / sigma
    ei = imp * norm.cdf(z) + sigma * norm.pdf(z)
    ei[sigma <= 1e-12] = 0.0
    return ei


class BayesianOptimization(BaseOptimizer):
    name = "bayesian_optimization"
    is_stochastic = True
    is_ml = True
    family = "bayesian"

    def __init__(self, n_init: int | None = None, n_candidates: int = 1500,
                 xi: float = 0.01, kernel_nu: float = 2.5, batch_size: int = 2):
        self.n_init = n_init
        self.n_candidates = n_candidates
        self.xi = xi
        self.kernel_nu = kernel_nu
        self.batch_size = batch_size

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        import warnings

        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C

        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        span = upper - lower
        ev = Evaluator(objective, lower, upper, budget)
        surrogate_time = 0.0

        n_init = self.n_init or max(8, budget // 8)
        n_init = min(n_init, budget)
        X = list(lhs_sample(rng, n_init, lower, upper))
        y = [ev(x) for x in X]

        kernel = C(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(len(lower)) * 0.3, length_scale_bounds=(1e-2, 1e2),
            nu=self.kernel_nu)

        while ev.remaining > 0:
            Xa = np.asarray(X)
            ya = np.asarray(y, float)
            # standardise inputs to [0,1] for the GP
            Xn = (Xa - lower) / span
            ts = time.perf_counter()
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                          alpha=1e-6, n_restarts_optimizer=0,
                                          random_state=int(rng.integers(0, 2**31 - 1)))
            gp.fit(Xn, ya)
            cand = (uniform_sample(rng, self.n_candidates, lower, upper) - lower) / span
            mu, std = gp.predict(cand, return_std=True)
            surrogate_time += time.perf_counter() - ts

            ei = _expected_improvement(mu, std, best=float(np.min(ya)), xi=self.xi)
            order = np.argsort(ei)[::-1]
            batch = min(self.batch_size, ev.remaining)
            for j in order[:batch]:
                if ev.remaining <= 0:
                    break
                x_next = lower + cand[j] * span
                f_next = ev(x_next)
                X.append(x_next)
                y.append(f_next)

        return self._finalize(self.name, ev, t0, surrogate_time=surrogate_time,
                              extra={"n_init": n_init})