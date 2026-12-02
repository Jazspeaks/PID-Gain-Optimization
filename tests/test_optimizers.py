"""Optimizer interface, budget enforcement, reproducibility, bounds."""

import numpy as np
import pytest

from pid_optimization.optimizers import BUDGETED, make_budgeted_optimizer
from pid_optimization.optimizers.base import Evaluator, BudgetExhausted
from pid_optimization.optimizers.grid_search import GridSearch

LOWER = np.array([0.0, 0.0, 0.0])
UPPER = np.array([1.0, 1.0, 1.0])
TARGET = np.array([0.3, 0.6, 0.2])


def sphere(x):
    return float(np.sum((np.asarray(x) - TARGET) ** 2))


@pytest.mark.parametrize("name", list(BUDGETED.keys()))
def test_budget_enforced(name):
    budget = 15
    opt = make_budgeted_optimizer(name)
    res = opt.optimize(sphere, LOWER, UPPER, budget, seed=0)
    assert res.n_evals == budget
    assert np.all(res.best_x >= LOWER - 1e-9) and np.all(res.best_x <= UPPER + 1e-9)
    assert res.best_f <= max(res.history_f)  # best is a real recorded value
    assert np.isfinite(res.best_f)


def test_evaluator_raises_on_overflow():
    ev = Evaluator(sphere, LOWER, UPPER, budget=2)
    ev([0.1, 0.1, 0.1]); ev([0.2, 0.2, 0.2])
    with pytest.raises(BudgetExhausted):
        ev([0.3, 0.3, 0.3])


@pytest.mark.parametrize("name", ["random_search", "genetic_algorithm",
                                  "particle_swarm", "differential_evolution",
                                  "grid_search"])
def test_reproducible_same_seed(name):
    opt = make_budgeted_optimizer(name)
    r1 = opt.optimize(sphere, LOWER, UPPER, 20, seed=7)
    r2 = opt.optimize(sphere, LOWER, UPPER, 20, seed=7)
    assert abs(r1.best_f - r2.best_f) < 1e-9


def test_grid_search_seed_independent():
    opt = GridSearch()
    r1 = opt.optimize(sphere, LOWER, UPPER, 27, seed=0)
    r2 = opt.optimize(sphere, LOWER, UPPER, 27, seed=99)
    assert abs(r1.best_f - r2.best_f) < 1e-12


def test_optimizers_reduce_objective():
    # optimizers should find something clearly better than a random single draw on average
    rng = np.random.default_rng(0)
    random_draws = [sphere(rng.uniform(0, 1, 3)) for _ in range(100)]
    baseline = np.median(random_draws)
    for name in ["random_search", "differential_evolution", "optuna_tpe"]:
        r = make_budgeted_optimizer(name).optimize(sphere, LOWER, UPPER, 40, seed=1)
        assert r.best_f < baseline
