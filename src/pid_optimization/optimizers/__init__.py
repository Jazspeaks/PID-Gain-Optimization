"""Optimizer registry.

Nine *budgeted* optimizers (random/grid search, GA, PSO, DE, BO, TPE, RF, NN)
consume a true-evaluation budget; two *conventional baselines* (manual gains and
Ziegler-Nichols) each perform a single evaluation and are reported separately.
"""

from __future__ import annotations

from .base import BaseOptimizer, BudgetExhausted, Evaluator, OptimizeResult
from .baseline import FixedGainsOptimizer, ZieglerNicholsOptimizer
from .bayesian_optimization import BayesianOptimization
from .differential_evolution import DifferentialEvolution
from .genetic_algorithm import GeneticAlgorithm
from .grid_search import GridSearch
from .neural_network import NeuralNetworkOptimizer
from .optuna_tpe import OptunaTPE
from .particle_swarm import ParticleSwarm
from .random_forest import RandomForestOptimizer
from .random_search import RandomSearch

#: Budgeted optimizers keyed by name (order defines default table order).
BUDGETED: dict[str, type[BaseOptimizer]] = {
    "random_search": RandomSearch,
    "grid_search": GridSearch,
    "genetic_algorithm": GeneticAlgorithm,
    "particle_swarm": ParticleSwarm,
    "differential_evolution": DifferentialEvolution,
    "bayesian_optimization": BayesianOptimization,
    "optuna_tpe": OptunaTPE,
    "random_forest": RandomForestOptimizer,
    "neural_network": NeuralNetworkOptimizer,
}

CONVENTIONAL: list[str] = ["manual", "ziegler_nichols"]

#: Full ordered list of optimizer identifiers.
ALL_OPTIMIZERS: list[str] = CONVENTIONAL + list(BUDGETED.keys())

#: Families for grouping in tables/plots.
FAMILY: dict[str, str] = {
    "manual": "conventional",
    "ziegler_nichols": "conventional",
    "random_search": "conventional-search",
    "grid_search": "conventional-search",
    "genetic_algorithm": "metaheuristic",
    "particle_swarm": "metaheuristic",
    "differential_evolution": "metaheuristic",
    "bayesian_optimization": "bayesian",
    "optuna_tpe": "bayesian",
    "random_forest": "ml-surrogate",
    "neural_network": "ml-surrogate",
}

#: Pretty display labels.
LABELS: dict[str, str] = {
    "manual": "Manual",
    "ziegler_nichols": "Ziegler-Nichols",
    "random_search": "Random Search",
    "grid_search": "Grid Search",
    "genetic_algorithm": "Genetic Algorithm",
    "particle_swarm": "PSO",
    "differential_evolution": "Differential Evolution",
    "bayesian_optimization": "Bayesian Opt. (GP-EI)",
    "optuna_tpe": "TPE (Optuna)",
    "random_forest": "Random Forest Surrogate",
    "neural_network": "Neural Network Surrogate",
}


def make_budgeted_optimizer(name: str) -> BaseOptimizer:
    """Instantiate a budgeted optimizer by name with default hyperparameters."""
    if name not in BUDGETED:
        raise KeyError(f"Unknown budgeted optimizer: {name!r}")
    return BUDGETED[name]()


__all__ = [
    "BaseOptimizer", "Evaluator", "OptimizeResult", "BudgetExhausted",
    "FixedGainsOptimizer", "ZieglerNicholsOptimizer",
    "BUDGETED", "CONVENTIONAL", "ALL_OPTIMIZERS", "FAMILY", "LABELS",
    "make_budgeted_optimizer",
]