"""Descriptive statistics, confidence intervals and significance testing.

All analyses operate on the per-run summary table produced by the experiment
runner (one row per plant/optimizer/seed/budget with validation metrics of the
independently re-simulated best gains).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .optimizers import CONVENTIONAL, FAMILY, LABELS

#: A run is counted as a "specification success" if the validated controller is
#: stable, settles within the horizon, overshoots by at most 10 % and leaves a
#: steady-state error of at most 2 % of the reference.
OS_LIMIT = 10.0
ESS_LIMIT = 0.02


def _is_success(row) -> bool:
    try:
        return bool(row["val_stable"]) and bool(row["val_settled"]) and \
            (row["val_overshoot_pct"] is not None) and (row["val_overshoot_pct"] <= OS_LIMIT) and \
            (abs(row["val_steady_state_error"]) <= ESS_LIMIT)
    except Exception:
        return False


def t_confidence_interval(x: np.ndarray, conf: float = 0.95) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        m = float(np.mean(x)) if n else float("nan")
        return (m, m)
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    h = se * stats.t.ppf(0.5 + conf / 2, df=n - 1)
    return (float(m - h), float(m + h))


def summarize_runs(runs: pd.DataFrame, budget: int | None = None) -> pd.DataFrame:
    """Compute per (plant, optimizer) summary statistics of the objective."""
    df = runs.copy()
    if budget is not None:
        df = df[df["budget"] == budget]
    rows = []
    for (plant, opt), g in df.groupby(["plant", "optimizer"]):
        j = g["best_J"].to_numpy(dtype=float)
        lo, hi = t_confidence_interval(j)
        q1, q3 = np.percentile(j, [25, 75])
        success = np.mean([_is_success(r) for _, r in g.iterrows()])
        rows.append({
            "plant": plant, "optimizer": opt, "family": FAMILY.get(opt, ""),
            "label": LABELS.get(opt, opt), "n": len(g),
            "mean": float(np.mean(j)), "median": float(np.median(j)),
            "std": float(np.std(j, ddof=1)) if len(j) > 1 else 0.0,
            "min": float(np.min(j)), "max": float(np.max(j)),
            "iqr": float(q3 - q1), "ci_low": lo, "ci_high": hi,
            "success_rate": float(success),
            "stability_rate": float(g["val_stable"].astype(float).mean()),
            "mean_runtime_s": float(g["runtime_s"].mean()),
            "mean_surrogate_time_s": float(g["surrogate_time_s"].mean()),
            "mean_settling_time": float(pd.to_numeric(g["val_settling_time"], errors="coerce").mean()),
            "mean_overshoot_pct": float(g["val_overshoot_pct"].astype(float).mean()),
            "mean_iae": float(g["val_iae"].astype(float).mean()),
            "mean_ess": float(g["val_steady_state_error"].astype(float).mean()),
        })
    out = pd.DataFrame(rows)
    order = list(LABELS.keys())
    out["__o"] = out["optimizer"].map({k: i for i, k in enumerate(order)})
    return out.sort_values(["plant", "__o"]).drop(columns="__o").reset_index(drop=True)


def improvement_vs_baseline(summary: pd.DataFrame) -> pd.DataFrame:
    """Percentage improvement in mean objective vs the conventional baselines."""
    rows = []
    for plant, g in summary.groupby("plant"):
        base = {}
        for b in CONVENTIONAL:
            mask = g["optimizer"] == b
            if mask.any():
                base[b] = float(g.loc[mask, "mean"].iloc[0])
        best_base = min(base.values()) if base else None
        for _, r in g.iterrows():
            for bname, bval in base.items():
                imp = (bval - r["mean"]) / bval * 100.0 if bval not in (0, None) else np.nan
                rows.append({"plant": plant, "optimizer": r["optimizer"],
                             "baseline": bname, "improvement_pct": float(imp)})
    return pd.DataFrame(rows)


def friedman_test(runs: pd.DataFrame, budget: int | None = None,
                  include_conventional: bool = False) -> dict:
    """Friedman test across optimizers using per-seed best objective.

    The tested algorithms must have results for the same set of seeds.  The
    test asks whether at least one algorithm differs in median performance.
    """
    df = runs.copy()
    if budget is not None:
        df = df[df["budget"] == budget]
    algs = [a for a in df["optimizer"].unique()
            if include_conventional or a not in CONVENTIONAL]
    results = {}
    for plant, g in df.groupby("plant"):
        # keep only algs that have all seeds present
        pivot = g.pivot_table(index="seed", columns="optimizer", values="best_J")
        cols = [a for a in algs if a in pivot.columns]
        sub = pivot[cols].dropna()
        if sub.shape[0] < 3 or sub.shape[1] < 2:
            results[plant] = {"statistic": np.nan, "p_value": np.nan,
                              "n_seeds": int(sub.shape[0]), "algorithms": cols,
                              "note": "insufficient data"}
            continue
        stat, p = stats.friedmanchisquare(*[sub[c].to_numpy() for c in cols])
        results[plant] = {"statistic": float(stat), "p_value": float(p),
                          "n_seeds": int(sub.shape[0]), "algorithms": cols,
                          "note": "significant" if p < 0.05 else "not significant"}
    return results


def _holm_correction(pvals: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def pairwise_wilcoxon(runs: pd.DataFrame, reference: str = "manual",
                      budget: int | None = None) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank test of each algorithm vs a reference
    algorithm, using per-seed best objective; Holm correction across comparisons.
    """
    df = runs.copy()
    if budget is not None:
        df = df[df["budget"] == budget]
    rows = []
    for plant, g in df.groupby("plant"):
        pivot = g.pivot_table(index="seed", columns="optimizer", values="best_J")
        if reference not in pivot.columns:
            continue
        ref = pivot[reference]
        for alg in pivot.columns:
            if alg == reference:
                continue
            pair = pivot[[alg, reference]].dropna()
            if pair.shape[0] < 5:
                continue
            try:
                stat, p = stats.wilcoxon(pair[alg], pair[reference])
            except ValueError:
                stat, p = np.nan, np.nan
            rows.append({"plant": plant, "optimizer": alg, "reference": reference,
                         "n_pairs": int(pair.shape[0]), "statistic": float(stat),
                         "p_raw": float(p) if np.isfinite(p) else np.nan,
                         "median_diff": float((pair[alg] - pair[reference]).median())})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = np.nan
        for plant, idx in out.groupby("plant").groups.items():
            mask = out.index.isin(idx)
            pv = out.loc[mask, "p_raw"].to_numpy()
            finite = np.isfinite(pv)
            if finite.any():
                adj = np.full_like(pv, np.nan)
                adj[finite] = _holm_correction(pv[finite])
                out.loc[mask, "p_holm"] = adj
        out["significant_holm"] = out["p_holm"] < 0.05
    return out


def ranking_table(summary: pd.DataFrame, budget: int | None = None) -> pd.DataFrame:
    """Rank optimizers by mean objective within each plant (1 = best)."""
    df = summary if budget is None else summary  # summary already filtered upstream
    df = df.copy()
    df["rank"] = df.groupby("plant")["mean"].rank(method="min")
    return df.sort_values(["plant", "rank"]).reset_index(drop=True)