"""End-to-end experiment runner and dataset generation (small config)."""

import numpy as np
import pandas as pd

from pid_optimization.experiment import ExperimentRunner, DATASET_COLUMNS, RUN_COLUMNS


def _tiny_cfg(tmp_path):
    return {
        "simulation": {"dt": 0.02, "t_end": 6.0},
        "reference": {"type": "step", "amplitude": 1.0},
        "controller": {"form": "filtered", "derivative_filter_time_constant": 0.05},
        "objective": {"weights": {"iae": 1.0, "overshoot": 0.6, "settling": 0.4,
                                  "ess": 1.0, "effort": 0.1},
                      "overshoot_tolerance_pct": 5.0, "instability_penalty": 1.0e4},
        "bounds": {"default": {"kp": [0, 50], "ki": [0, 50], "kd": [0, 10]}, "per_plant": {}},
        "experiment": {"seeds": [0], "budgets": [10], "main_budget": 10,
                       "plants": ["second_order_critically_damped"],
                       "optimizers": ["manual", "ziegler_nichols", "random_search"]},
        "paths": {"data": str(tmp_path / "data"), "results": str(tmp_path / "results"),
                  "reports": str(tmp_path / "reports")},
    }


def test_experiment_end_to_end(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    runner = ExperimentRunner(cfg, mode="qtest", resume=False)
    runs_path, data_path = runner.run(budget_sensitivity=False)

    runs = pd.read_csv(runs_path)
    data = pd.read_csv(data_path)

    for c in RUN_COLUMNS:
        assert c in runs.columns
    for c in DATASET_COLUMNS:
        assert c in data.columns

    # manual + ziegler_nichols + random_search = 3 runs
    assert set(runs["optimizer"]) == {"manual", "ziegler_nichols", "random_search"}
    rs = runs[runs["optimizer"] == "random_search"].iloc[0]
    assert int(rs["n_evals"]) == 10
    # dataset rows for random search equals its budget
    assert len(data[data["optimizer"] == "random_search"]) == 10
    # validated gains present and objective finite
    assert np.isfinite(rs["best_J"])
    assert {"val_iae", "val_settling_time", "val_stable"}.issubset(runs.columns)


def test_resume_skips_completed(tmp_path):
    cfg = _tiny_cfg(tmp_path)
    r1 = ExperimentRunner(cfg, mode="qtest2", resume=False)
    runs_path, _ = r1.run()
    n1 = len(pd.read_csv(runs_path))
    # second pass with resume should add nothing
    r2 = ExperimentRunner(cfg, mode="qtest2", resume=True)
    runs_path2, _ = r2.run()
    n2 = len(pd.read_csv(runs_path2))
    assert n2 == n1
