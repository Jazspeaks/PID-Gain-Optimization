"""Tree-structured Parzen Estimator (TPE) optimisation via Optuna."""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult


class OptunaTPE(BaseOptimizer):
    """TPE Bayesian optimisation using Optuna's maintained implementation."""

    name = "optuna_tpe"
    is_stochastic = True
    is_ml = True
    family = "bayesian"

    def __init__(self, n_startup_trials: int | None = None, n_ei_candidates: int = 24):
        self.n_startup_trials = n_startup_trials
        self.n_ei_candidates = n_ei_candidates

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        import optuna
        from optuna.samplers import TPESampler

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        t0 = time.perf_counter()
        lower = np.asarray(lower, float)
        upper = np.asarray(upper, float)
        ev = Evaluator(objective, lower, upper, budget)

        n_start = self.n_startup_trials or max(10, budget // 10)
        sampler = TPESampler(seed=int(seed), n_startup_trials=int(n_start),
                             n_ei_candidates=self.n_ei_candidates)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        def _obj(trial):
            kp = trial.suggest_float("kp", float(lower[0]), float(upper[0]))
            ki = trial.suggest_float("ki", float(lower[1]), float(upper[1]))
            kd = trial.suggest_float("kd", float(lower[2]), float(upper[2]))
            return ev(np.array([kp, ki, kd]))

        study.optimize(_obj, n_trials=int(budget), show_progress_bar=False,
                       catch=())
        return self._finalize(self.name, ev, t0,
                              extra={"n_startup_trials": int(n_start)})