"""Conventional baselines: manual gains and Ziegler-Nichols."""

from __future__ import annotations

import time

import numpy as np

from .base import BaseOptimizer, Evaluator, OptimizeResult


class FixedGainsOptimizer(BaseOptimizer):
    """Evaluate a single, pre-specified gain triple (e.g. manual baseline).

    This is a deterministic 'baseline', not a search.  It performs exactly one
    true simulation.  The supplied gains are clipped to the search box.
    """

    name = "manual"
    is_stochastic = False
    family = "conventional"

    def __init__(self, gains: list[float]):
        self.gains = np.asarray(gains, dtype=float)

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        t0 = time.perf_counter()
        ev = Evaluator(objective, lower, upper, budget=1)
        ev(self.gains)
        return self._finalize(self.name, ev, t0,
                              extra={"note": "single manual gain set"})


class ZieglerNicholsOptimizer(BaseOptimizer):
    """Evaluate Ziegler-Nichols reaction-curve PID gains.

    The ZN gains are computed outside the search (by open-loop identification);
    this optimizer simply evaluates them through the *same* closed-loop objective
    so that the baseline is directly comparable.  If ZN is not applicable for
    the plant, the best point of a coarse random probe (1 evaluation at the box
    centre) is reported and the non-applicability is flagged.
    """

    name = "ziegler_nichols"
    is_stochastic = False
    family = "conventional"

    def __init__(self, kp: float, ki: float, kd: float, applicable: bool = True):
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.applicable = bool(applicable)

    def optimize(self, objective, lower, upper, budget, seed) -> OptimizeResult:
        t0 = time.perf_counter()
        ev = Evaluator(objective, lower, upper, budget=1)
        gains = np.array([self.kp, self.ki, self.kd], dtype=float)
        ev(gains)
        return self._finalize(self.name, ev, t0,
                              extra={"zn_applicable": self.applicable})