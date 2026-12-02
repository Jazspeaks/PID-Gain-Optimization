"""Experiment orchestration, dataset generation and resumable benchmark runs.

The runner enforces identical experimental conditions across algorithms:
same plant, horizon, reference, gain bounds, objective and evaluation budget.
Each stochastic optimizer is run over multiple seeds.  Every true simulation is
logged (gains, all metrics, objective) into a dataset, so that surrogate models
can later be trained on *actual* plant simulations.

Checkpointing
-------------
The per-run summary table is appended to ``results/tables/runs_<mode>.csv`` and
the per-evaluation dataset to ``data/dataset_<mode>.csv``.  On restart, completed
(plant, optimizer, seed, budget) combinations are skipped, so an interrupted
benchmark resumes without recomputation.
"""

from __future__ import annotations

import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .controller import manual_baseline_gains, ziegler_nichols_open_loop
from .objective import ObjectiveConfig, StepResponseObjective
from .optimizers import (ALL_OPTIMIZERS, BUDGETED, FAMILY, LABELS,
                         make_budgeted_optimizer)
from .optimizers.baseline import FixedGainsOptimizer, ZieglerNicholsOptimizer
from .plants import build_plants
from .utils import ensure_dir, get_logger, resolve_path

RUN_COLUMNS = [
    "mode", "plant", "optimizer", "family", "seed", "budget",
    "best_kp", "best_ki", "best_kd", "best_J",
    "n_evals", "runtime_s", "surrogate_time_s",
    "val_stable", "val_settled", "val_rise_time", "val_settling_time",
    "val_peak_time", "val_overshoot_pct", "val_steady_state_error",
    "val_iae", "val_ise", "val_itae", "val_itse", "val_rmse",
    "val_control_effort", "val_control_variation",
]

DATASET_COLUMNS = [
    "plant", "optimizer", "seed", "budget", "eval_num",
    "kp", "ki", "kd", "stable", "settled",
    "rise_time", "settling_time", "peak_time", "overshoot_pct",
    "steady_state_error", "iae", "ise", "itae", "itse", "rmse",
    "control_effort", "control_variation", "objective", "sim_time_s",
]


def simulation_setup(cfg: dict):
    """Return (t, ref_amplitude, controller_form, derivative_filter, objective_cfg)."""
    sim = cfg["simulation"]
    t = np.arange(0.0, float(sim["t_end"]), float(sim["dt"]))
    ref = float(cfg["reference"]["amplitude"])
    ctrl = cfg["controller"]
    oc = cfg["objective"]
    obj_cfg = ObjectiveConfig(
        weights=dict(oc["weights"]),
        overshoot_tolerance_pct=float(oc["overshoot_tolerance_pct"]),
        instability_penalty=float(oc["instability_penalty"]),
    )
    return t, ref, ctrl["form"], float(ctrl["derivative_filter_time_constant"]), obj_cfg


def gain_bounds(cfg: dict, plant_key: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (lower, upper) arrays ordered [kp, ki, kd] for a plant."""
    b = cfg["bounds"]
    spec = dict(b["default"])
    if plant_key in b.get("per_plant", {}):
        spec.update(b["per_plant"][plant_key])
    lower = np.array([spec["kp"][0], spec["ki"][0], spec["kd"][0]], dtype=float)
    upper = np.array([spec["kp"][1], spec["ki"][1], spec["kd"][1]], dtype=float)
    return lower, upper


def _resolve_plants(cfg: dict) -> list[str]:
    plants = build_plants()
    p = cfg["experiment"]["plants"]
    if p == "all" or p is None:
        return list(plants.keys())
    return [k for k in p if k in plants]


def _resolve_optimizers(cfg: dict) -> list[str]:
    o = cfg["experiment"]["optimizers"]
    if o == "all" or o is None:
        return list(ALL_OPTIMIZERS)
    return [k for k in o if k in ALL_OPTIMIZERS]


class ExperimentRunner:
    def __init__(self, cfg: dict, mode: str = "quick", resume: bool = True):
        self.cfg = cfg
        self.mode = mode
        self.resume = resume
        self.plants = build_plants()
        (self.t, self.ref, self.form, self.dfilt, self.obj_cfg) = simulation_setup(cfg)
        self.logger = get_logger(
            "experiment", resolve_path(cfg["paths"]["results"]) / "logs" / f"run_{mode}.log")

    # ------------------------------------------------------------------
    def build_objective(self, plant_key: str) -> StepResponseObjective:
        return StepResponseObjective(self.plants[plant_key].tf, self.t, self.ref,
                                     self.form, self.dfilt, self.obj_cfg)

    def _make_logging_objective(self, plant_key, optimizer_name, seed, budget, obj, rows):
        def f(x):
            t0 = time.perf_counter()
            J, met, info = obj.evaluate(x)
            sim_t = time.perf_counter() - t0
            row = {
                "plant": plant_key, "optimizer": optimizer_name, "seed": int(seed),
                "budget": int(budget), "eval_num": len(rows) + 1,
                "kp": float(x[0]), "ki": float(x[1]), "kd": float(x[2]),
                "stable": met["stable"], "settled": met["settled"],
                "objective": float(J), "sim_time_s": sim_t,
            }
            for mf in ["rise_time", "settling_time", "peak_time", "overshoot_pct",
                       "steady_state_error", "iae", "ise", "itae", "itse", "rmse",
                       "control_effort", "control_variation"]:
                row[mf] = met[mf]
            rows.append(row)
            return J
        return f

    def validate_gains(self, plant_key: str, gains: np.ndarray) -> dict:
        """Independently re-simulate optimised gains on the true plant."""
        obj = self.build_objective(plant_key)
        J, met, _ = obj.evaluate(gains)
        out = {f"val_{k}": met[k] for k in
               ["stable", "settled", "rise_time", "settling_time", "peak_time",
                "overshoot_pct", "steady_state_error", "iae", "ise", "itae", "itse",
                "rmse", "control_effort", "control_variation"]}
        return out

    # ------------------------------------------------------------------
    def _run_one(self, plant_key, opt, optimizer_name, seed, budget, lower, upper):
        obj = self.build_objective(plant_key)
        rows: list[dict] = []
        logging_obj = self._make_logging_objective(
            plant_key, optimizer_name, seed, budget, obj, rows)
        res = opt.optimize(logging_obj, lower, upper, budget, seed)
        val = self.validate_gains(plant_key, res.best_x)
        run_row = {
            "mode": self.mode, "plant": plant_key, "optimizer": optimizer_name,
            "family": FAMILY[optimizer_name], "seed": int(seed), "budget": int(budget),
            "best_kp": float(res.best_x[0]), "best_ki": float(res.best_x[1]),
            "best_kd": float(res.best_x[2]), "best_J": float(res.best_f),
            "n_evals": int(res.n_evals), "runtime_s": float(res.runtime),
            "surrogate_time_s": float(res.surrogate_time),
        }
        run_row.update(val)
        return run_row, rows

    def _make_baseline(self, plant_key: str):
        """Return list of (name, optimizer) baselines for a plant."""
        spec = self.plants[plant_key]
        mg = manual_baseline_gains()
        zn = ziegler_nichols_open_loop(spec.tf_delay_free, delay=spec.time_delay)
        baselines = [("manual", FixedGainsOptimizer([mg["kp"], mg["ki"], mg["kd"]]))]
        if zn.applicable:
            baselines.append(("ziegler_nichols",
                              ZieglerNicholsOptimizer(zn.kp, zn.ki, zn.kd, True)))
        else:
            # not applicable -> use a coarse placeholder at the box centre with a flag
            lo, hi = gain_bounds(self.cfg, plant_key)
            centre = 0.5 * (lo + hi)
            baselines.append(("ziegler_nichols",
                              FixedGainsOptimizer(centre)))
            self.logger.info("ZN not applicable for %s: %s", plant_key, zn.reason)
        return baselines

    # ------------------------------------------------------------------
    def run(self, budget_sensitivity: bool = False):
        ensure_dir(self.cfg["paths"]["data"])
        ensure_dir(resolve_path(self.cfg["paths"]["results"]) / "tables")
        runs_path = resolve_path(self.cfg["paths"]["results"]) / "tables" / f"runs_{self.mode}.csv"
        data_path = resolve_path(self.cfg["paths"]["data"]) / f"dataset_{self.mode}.csv"

        completed = set()
        if self.resume and runs_path.exists():
            try:
                prev = pd.read_csv(runs_path)
                completed = set(zip(prev["plant"], prev["optimizer"],
                                    prev["seed"], prev["budget"]))
                self.logger.info("Resuming: %d runs already complete.", len(completed))
            except Exception:
                completed = set()

        runs_file = runs_path
        data_file = data_path
        first_run_write = not runs_path.exists() or runs_path.stat().st_size == 0
        first_data_write = not data_path.exists() or data_path.stat().st_size == 0

        plan = self._build_plan(budget_sensitivity)
        self.logger.info("Planned %d runs (mode=%s).", len(plan), self.mode)

        for (plant_key, optimizer_name, seed, budget) in plan:
            key = (plant_key, optimizer_name, seed, budget)
            if key in completed:
                continue
            lower, upper = gain_bounds(self.cfg, plant_key)
            if optimizer_name in ("manual", "ziegler_nichols"):
                opt = dict(self._make_baseline(plant_key))[optimizer_name]
            else:
                opt = make_budgeted_optimizer(optimizer_name)
            try:
                run_row, rows = self._run_one(plant_key, opt, optimizer_name,
                                              seed, budget, lower, upper)
            except Exception as exc:  # log and continue
                self.logger.exception("Run failed %s", key)
                continue

            pd.DataFrame([run_row], columns=RUN_COLUMNS).to_csv(
                runs_file, mode="a", header=first_run_write, index=False)
            first_run_write = False
            pd.DataFrame(rows, columns=DATASET_COLUMNS).to_csv(
                data_file, mode="a", header=first_data_write, index=False)
            first_data_write = False
            self.logger.info("done %-32s seed=%s budget=%s J=%.4f (%.2fs)",
                             f"{plant_key}/{optimizer_name}", seed, budget,
                             run_row["best_J"], run_row["runtime_s"])

        self.logger.info("Experiment finished. Runs -> %s ; Dataset -> %s",
                         runs_file, data_file)
        return runs_file, data_file

    def _build_plan(self, budget_sensitivity: bool):
        exp = self.cfg["experiment"]
        seeds = [int(s) for s in exp["seeds"]]
        optimizers = _resolve_optimizers(self.cfg)
        plan = []
        if not budget_sensitivity:
            main_budget = int(exp["main_budget"])
            for plant_key in _resolve_plants(self.cfg):
                for opt_name in optimizers:
                    if opt_name in ("manual", "ziegler_nichols"):
                        plan.append((plant_key, opt_name, 0, main_budget))
                    else:
                        for seed in seeds:
                            plan.append((plant_key, opt_name, seed, main_budget))
        else:
            sens_plants = exp.get("budget_sensitivity_plants", _resolve_plants(self.cfg)[:1])
            budgets = [int(b) for b in exp["budgets"]]
            for plant_key in sens_plants:
                for opt_name in optimizers:
                    if opt_name in ("manual", "ziegler_nichols"):
                        continue
                    for budget in budgets:
                        for seed in seeds:
                            plan.append((plant_key, opt_name, seed, budget))
        return plan


def run_experiment(cfg: dict, mode: str = "quick", budget_sensitivity: bool = False,
                   resume: bool = True):
    runner = ExperimentRunner(cfg, mode=mode, resume=resume)
    return runner.run(budget_sensitivity=budget_sensitivity)