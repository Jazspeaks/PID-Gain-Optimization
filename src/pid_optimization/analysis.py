"""Post-processing analysis: statistics tables, all figures, robustness and
surrogate-model evaluation.  Driven by ``main.py`` after a benchmark run.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import visualization as viz
from .experiment import gain_bounds, simulation_setup
from .ml_surrogates import train_surrogates
from .objective import ObjectiveConfig
from .optimizers import CONVENTIONAL, LABELS
from .plants import build_plants
from .robustness import run_robustness
from .statistics import (friedman_test, improvement_vs_baseline, pairwise_wilcoxon,
                         ranking_table, summarize_runs)
from .utils import ensure_dir, get_logger, resolve_path

logger = get_logger("analysis")


def _best_gains_by_optimizer(runs, plant_key, budget):
    df = runs[(runs["plant"] == plant_key) & (runs["budget"] == budget)]
    out = {}
    for opt, g in df.groupby("optimizer"):
        i = g["best_J"].idxmin()
        out[opt] = np.array([g.loc[i, "best_kp"], g.loc[i, "best_ki"], g.loc[i, "best_kd"]])
    return out


def weight_sensitivity(runs, cfg, plant_key, budget) -> pd.DataFrame:
    """Re-evaluate each controller's stored validation metrics under perturbed
    objective weights (no re-optimisation: isolates the effect of the weights).
    """
    w0 = cfg["objective"]["weights"]
    A = abs(cfg["reference"]["amplitude"]) or 1.0
    T = float(cfg["simulation"]["t_end"])
    configs = {
        "default": dict(w0),
        "IAE-heavy": {**w0, "iae": w0["iae"] * 3},
        "effort-heavy": {**w0, "effort": max(w0["effort"], 0.05) * 10},
        "overshoot-heavy": {**w0, "overshoot": w0["overshoot"] * 3},
        "ess-heavy": {**w0, "ess": w0["ess"] * 3},
        "uniform": {k: 1.0 for k in w0},
    }
    df = runs[(runs["plant"] == plant_key) & (runs["budget"] == budget)]
    rows = []
    for opt, g in df.groupby("optimizer"):
        i = g["best_J"].idxmin()
        r = g.loc[i]
        iae_n = float(r["val_iae"]) / (A * T)
        ts_n = (float(r["val_settling_time"]) / T) if pd.notna(r["val_settling_time"]) else 1.0
        os_ex = max(0.0, float(r["val_overshoot_pct"]) - cfg["objective"]["overshoot_tolerance_pct"]) / 100.0
        ess = abs(float(r["val_steady_state_error"])) / A
        eff = float(r["val_control_effort"]) / (A * T)
        for cname, w in configs.items():
            J = (w["iae"] * iae_n + w["overshoot"] * os_ex + w["settling"] * ts_n
                 + w["ess"] * ess + w["effort"] * eff)
            rows.append({"plant": plant_key, "optimizer": opt, "config": cname, "best_J": float(J)})
    return pd.DataFrame(rows)


def budget_sensitivity_table(runs, plant_key, budgets=(100, 300, 500)) -> pd.DataFrame:
    """Mean/spread of best objective per optimizer at each evaluation budget.

    Uses the dedicated budget sweep (same plant across budgets 100/300/500).
    Conventional (single-evaluation) baselines are excluded.
    """
    df = runs[(runs["plant"] == plant_key) & (runs["budget"].isin(list(budgets)))]
    df = df[~df["optimizer"].isin(CONVENTIONAL)]
    df = df[df["best_J"].notna()]
    rows = []
    for (opt, b), g in df.groupby(["optimizer", "budget"]):
        rows.append({
            "plant": plant_key, "optimizer": opt, "budget": int(b),
            "mean_best_J": float(g["best_J"].mean()),
            "std_best_J": float(g["best_J"].std(ddof=1)) if len(g) > 1 else 0.0,
            "n": int(len(g)),
        })
    return pd.DataFrame(rows)


def generate_outputs(cfg, mode="benchmark", budget=None, detail_plants=None,
                     robustness_plants=None, do_robustness=True, do_surrogates=True,
                     surrogate_plant="second_order_critically_damped"):
    """Generate all tables, figures, robustness and surrogate analyses."""
    results_dir = resolve_path(cfg["paths"]["results"])
    tables_dir = ensure_dir(results_dir / "tables")
    viz.set_output_dir(results_dir / "figures")
    data_dir = resolve_path(cfg["paths"]["data"])

    runs = pd.read_csv(tables_dir / f"runs_{mode}.csv")
    dataset_path = data_dir / f"dataset_{mode}.csv"
    dataset = pd.read_csv(dataset_path) if dataset_path.exists() else pd.DataFrame()

    budget = budget or int(cfg["experiment"]["main_budget"])
    plants = build_plants()
    t, ref, form, dfilt, _ = simulation_setup(cfg)

    # ---------- statistical tables ----------
    summary = summarize_runs(runs, budget=budget)
    summary.to_csv(tables_dir / f"summary_{mode}.csv", index=False)
    improvements = improvement_vs_baseline(summary)
    improvements.to_csv(tables_dir / f"improvements_{mode}.csv", index=False)
    ranking = ranking_table(summary)
    ranking.to_csv(tables_dir / f"ranking_{mode}.csv", index=False)
    friedman = friedman_test(runs, budget=budget)
    with open(tables_dir / f"friedman_{mode}.json", "w") as f:
        json.dump(friedman, f, indent=2)
    # Paired post-hoc test: conventional baselines are deterministic (one run
    # per plant) and cannot be seed-paired, so we test each stochastic optimizer
    # against the random-search stochastic baseline.
    wilcoxon = pairwise_wilcoxon(runs, reference="manual", budget=budget)
    if wilcoxon.empty:
        wilcoxon = pairwise_wilcoxon(runs, reference="random_search", budget=budget)
    if not wilcoxon.empty:
        wilcoxon.to_csv(tables_dir / f"wilcoxon_{mode}.csv", index=False)

    # ---------- weight sensitivity ----------
    sens_frames = [weight_sensitivity(runs, cfg, p, budget) for p in plants]
    sens = pd.concat(sens_frames, ignore_index=True)
    sens.to_csv(tables_dir / f"weight_sensitivity_{mode}.csv", index=False)

    # ---------- budget sensitivity (100/300/500 sweep) ----------
    budgets = [int(b) for b in cfg["experiment"].get("budgets", [100, 300, 500])]
    sens_plant = cfg["experiment"].get("budget_sensitivity_plants", [list(plants)[0]])[0]
    budget_sens = budget_sensitivity_table(runs, sens_plant, budgets)
    budget_sens.to_csv(tables_dir / f"budget_sensitivity_{mode}.csv", index=False)

    # ---------- figures ----------
    figs = []
    detail_plants = detail_plants or list(plants.keys())
    for pk in detail_plants:
        gbo = _best_gains_by_optimizer(runs, pk, budget)
        if not gbo:
            continue
        best_opt = summary[summary["plant"] == pk].sort_values("mean").iloc[0]["optimizer"]
        conv = {"Manual": gbo.get("manual"), "Ziegler-Nichols": gbo.get("ziegler_nichols"),
                f"Best optimised ({LABELS.get(best_opt, best_opt)})": gbo.get(best_opt)}
        conv = {k: v for k, v in conv.items() if v is not None}
        figs.append(viz.fig_open_vs_closed(pk, plants[pk].tf, gbo[best_opt], t, form, dfilt, ref))
        figs.append(viz.fig_conventional_vs_optimized(pk, plants[pk].tf, conv, t, form, dfilt, ref))
        figs.append(viz.fig_step_comparison(pk, plants[pk].tf, gbo, t, form, dfilt, ref))
        figs.append(viz.fig_error_and_control(pk, plants[pk].tf, gbo, t, form, dfilt, ref))
        figs.append(viz.fig_bode(pk, plants[pk].tf, gbo, form, dfilt))
        figs.append(viz.fig_pole_zero(pk, plants[pk].tf, gbo, form, dfilt))
        if not dataset.empty:
            figs.append(viz.fig_convergence(dataset, pk, budget, None))
            figs.append(viz.fig_objective_boxplot(runs, pk, budget))
            figs.append(viz.fig_pareto(dataset, pk, budget))
            figs.append(viz.fig_gain_space_3d(dataset, pk, budget))
        figs.append(viz.fig_weight_sensitivity(sens, pk))

    figs.append(viz.fig_heatmap(summary))
    figs.append(viz.fig_gain_distributions(runs, budget))
    figs.append(viz.fig_runtime(runs, budget))
    figs.append(viz.fig_overshoot_settling(runs, budget))
    figs.append(viz.fig_budget_sensitivity(runs, sens_plant, budgets))
    figs = [f for f in figs if f is not None]
    # ---------- robustness ----------
    rob_df = None
    if do_robustness:
        rp = robustness_plants or ["second_order_critically_damped", "dc_motor"]
        # only keep plants that actually have results at this budget
        rp = [p for p in rp if p in plants and
              ((runs["plant"] == p) & (runs["budget"] == budget)).any()]
        try:
            rob_df = run_robustness(runs, cfg, rp, budget=budget)
            rob_df.to_csv(tables_dir / f"robustness_{mode}.csv", index=False)
            for pk in rp:
                gbo = _best_gains_by_optimizer(runs, pk, budget)
                try:
                    figs.append(viz.fig_disturbance_rejection(pk, plants[pk].tf, gbo, t, form, dfilt))
                    figs.append(viz.fig_robustness_comparison(rob_df, pk))
                except Exception:
                    logger.exception("robustness figure failed for %s", pk)
        except Exception:
            logger.exception("robustness analysis failed")

    # ---------- surrogate models ----------
    surrogate_metrics = {}
    if do_surrogates and not dataset.empty:
        try:
            surrogate_metrics = train_surrogates(
                dataset, surrogate_plant, budget,
                figures_dir=str(resolve_path(cfg["paths"]["results"]) / "figures"),
                models_dir=str(resolve_path(cfg["paths"]["results"]) / "models"))
        except Exception:
            logger.exception("surrogate analysis failed")

    figs = [f for f in figs if f is not None]
    return {
        "summary": summary, "improvements": improvements, "ranking": ranking,
        "friedman": friedman, "wilcoxon": wilcoxon, "weight_sensitivity": sens,
        "robustness": rob_df, "surrogate_metrics": surrogate_metrics,
        "figures": [str(f) for f in figs], "runs": runs, "dataset": dataset,
        "budget": budget,
    }