"""Publication-quality visualisations.

All figures are generated from *actual computed results* (simulations, the run
summary table or the per-evaluation dataset).  Each figure is exported as a
300 dpi PNG and as a vector PDF under ``results/figures``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .controller import pid_transfer_function  # noqa: E402
from .optimizers import CONVENTIONAL, FAMILY, LABELS  # noqa: E402
from .simulation import closed_loop_tf, simulate_closed_loop  # noqa: E402
from .utils import ensure_dir, resolve_path  # noqa: E402

_FIG_DIR: Path | None = None
_DPI = 300


def set_style():
    sns.set_theme(context="talk", style="whitegrid", palette="deep")
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": _DPI, "font.size": 11,
        "axes.titleweight": "bold", "axes.labelsize": 11,
        "legend.fontsize": 8.5, "figure.autolayout": False,
        "axes.grid": True, "grid.alpha": 0.3,
    })


def set_output_dir(path) -> Path:
    global _FIG_DIR
    _FIG_DIR = ensure_dir(path)
    return _FIG_DIR


def _save(fig, name: str):
    out = ensure_dir(_FIG_DIR or resolve_path("results/figures"))
    png = out / f"{name}.png"
    pdf = out / f"{name}.pdf"
    fig.savefig(png, dpi=_DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png


def _ordered_optimizers(optimizers):
    order = list(LABELS.keys())
    return [o for o in order if o in set(optimizers)]


def _sim(t, plant_tf, gains, form, dfilt, ref=1.0):
    C = pid_transfer_function(gains[0], gains[1], gains[2], form=form,
                              derivative_filter=dfilt)
    return simulate_closed_loop(plant_tf, C, t, ref)


# ---------------------------------------------------------------------------
# 1. open-loop vs closed-loop
# ---------------------------------------------------------------------------
def fig_open_vs_closed(plant_key, plant_tf, gains, t, form, dfilt, ref=1.0, title=""):
    import control as ct
    set_style()
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ol = np.asarray(ct.step_response(plant_tf, T=t).outputs).squeeze()
    cl = _sim(t, plant_tf, gains, form, dfilt, ref)
    ax.plot(t, ol, label="Open-loop", lw=2)
    ax.plot(t, cl.y, label="Closed-loop (optimised PID)", lw=2)
    ax.axhline(ref, ls="--", color="grey", lw=1, label="Reference")
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Output")
    ax.set_title(title or f"Open-loop vs closed-loop — {plant_key}")
    ax.legend()
    return _save(fig, f"01_open_vs_closed_{plant_key}")


# ---------------------------------------------------------------------------
# 2. conventional vs optimised
# ---------------------------------------------------------------------------
def fig_conventional_vs_optimized(plant_key, plant_tf, gains_dict, t, form, dfilt, ref=1.0):
    set_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.axhline(ref, ls="--", color="grey", lw=1, label="Reference")
    for label, gains in gains_dict.items():
        cl = _sim(t, plant_tf, gains, form, dfilt, ref)
        ax.plot(t, cl.y, lw=1.9, label=label)
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Output")
    ax.set_title(f"Conventional vs optimised PID — {plant_key}")
    ax.legend()
    return _save(fig, f"02_conventional_vs_optimized_{plant_key}")


# ---------------------------------------------------------------------------
# 3. step-response comparison across algorithms
# ---------------------------------------------------------------------------
def fig_step_comparison(plant_key, plant_tf, gains_by_opt, t, form, dfilt, ref=1.0):
    set_style()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axhline(ref, ls="--", color="grey", lw=1, label="Reference")
    for opt in _ordered_optimizers(gains_by_opt.keys()):
        cl = _sim(t, plant_tf, gains_by_opt[opt], form, dfilt, ref)
        ax.plot(t, cl.y, lw=1.5, label=LABELS.get(opt, opt))
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Output")
    ax.set_title(f"Step response across all algorithms — {plant_key}")
    ax.legend(ncol=2, fontsize=7.5)
    return _save(fig, f"03_step_comparison_{plant_key}")


# ---------------------------------------------------------------------------
# 4/5. tracking error and control signal
# ---------------------------------------------------------------------------
def fig_error_and_control(plant_key, plant_tf, gains_by_opt, t, form, dfilt, ref=1.0):
    set_style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    for opt in _ordered_optimizers(gains_by_opt.keys()):
        cl = _sim(t, plant_tf, gains_by_opt[opt], form, dfilt, ref)
        a1.plot(t, cl.error, lw=1.3, label=LABELS.get(opt, opt))
        a2.plot(t, cl.u, lw=1.3, label=LABELS.get(opt, opt))
    a1.set_ylabel("Tracking error e(t) = r - y"); a1.set_title(f"Tracking error — {plant_key}")
    a2.set_ylabel("Control signal u(t)"); a2.set_xlabel("Time [s]")
    a1.legend(ncol=2, fontsize=7)
    p1 = _save(fig, f"04_tracking_error_and_control_{plant_key}")
    return p1


# ---------------------------------------------------------------------------
# 6. convergence curves
# ---------------------------------------------------------------------------
def fig_convergence(dataset, plant_key, budget, path):
    set_style()
    df = dataset[(dataset["plant"] == plant_key) & (dataset["budget"] == budget)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for opt in _ordered_optimizers(df["optimizer"].unique()):
        if opt in CONVENTIONAL:
            continue
        g = df[df["optimizer"] == opt]
        curves = []
        for seed, gs in g.groupby("seed"):
            gs = gs.sort_values("eval_num")
            curves.append(np.minimum.accumulate(gs["objective"].to_numpy()))
        if not curves:
            continue
        L = min(len(c) for c in curves)
        arr = np.vstack([c[:L] for c in curves])
        grid = np.arange(1, L + 1)
        mean = arr.mean(axis=0)
        ax.plot(grid, mean, lw=1.6, label=LABELS.get(opt, opt))
    ax.set_xlabel("Objective-function evaluations"); ax.set_ylabel("Running-best objective J")
    ax.set_title(f"Convergence (mean over seeds) — {plant_key}, budget={budget}")
    ax.set_yscale("log")
    ax.legend(ncol=2, fontsize=7.5)
    return _save(fig, f"05_convergence_{plant_key}_b{budget}")


# ---------------------------------------------------------------------------
# 7/8. objective distributions / boxplots
# ---------------------------------------------------------------------------
def fig_objective_boxplot(runs, plant_key, budget):
    set_style()
    df = runs[(runs["plant"] == plant_key) & (runs["budget"] == budget)]
    order = _ordered_optimizers(df["optimizer"].unique())
    fig, ax = plt.subplots(figsize=(9, 4.8))
    data = [df[df["optimizer"] == o]["best_J"].to_numpy() for o in order]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6)
    for patch, o in zip(bp["boxes"], order):
        patch.set_facecolor(sns.color_palette("deep")[list(LABELS).index(o) % 10])
        patch.set_alpha(0.6)
    for i, d in enumerate(data):
        ax.scatter(np.random.default_rng(i).normal(i + 1, 0.05, len(d)), d, s=14,
                   color="k", alpha=0.6, zorder=3)
    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels([LABELS.get(o, o) for o in order], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Best objective J")
    ax.set_title(f"Objective distribution across seeds — {plant_key}, budget={budget}")
    return _save(fig, f"06_objective_boxplot_{plant_key}_b{budget}")


# ---------------------------------------------------------------------------
# 9. normalised heatmap
# ---------------------------------------------------------------------------
def fig_heatmap(summary):
    set_style()
    piv = summary.pivot_table(index="plant", columns="optimizer", values="mean")
    # normalise per plant to [0,1] (0 = best)
    norm = piv.sub(piv.min(axis=1), axis=0).div((piv.max(axis=1) - piv.min(axis=1)).replace(0, 1), axis=0)
    cols = _ordered_optimizers(norm.columns)
    norm = norm[cols]
    norm.columns = [LABELS.get(c, c) for c in cols]
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="RdYlGn_r", cbar_kws={"label": "Normalised objective (0=best)"}, ax=ax)
    ax.set_title("Normalised mean objective across algorithms and plants")
    ax.set_xlabel(""); ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
    return _save(fig, "07_heatmap_normalized")


# ---------------------------------------------------------------------------
# 10. gain distributions
# ---------------------------------------------------------------------------
def fig_gain_distributions(runs, budget):
    set_style()
    df = runs[runs["budget"] == budget]
    order = _ordered_optimizers(df["optimizer"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, gname in zip(axes, ["best_kp", "best_ki", "best_kd"]):
        data = [df[df["optimizer"] == o][gname].to_numpy() for o in order]
        ax.boxplot(data, widths=0.6)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels([LABELS.get(o, o) for o in order], rotation=40, ha="right", fontsize=7)
        ax.set_title(gname.replace("best_", "").upper())
    fig.suptitle(f"Optimised gain distributions (budget={budget}, all plants)", fontweight="bold")
    return _save(fig, "08_gain_distributions")


# ---------------------------------------------------------------------------
# 11. runtime comparison
# ---------------------------------------------------------------------------
def fig_runtime(runs, budget):
    set_style()
    df = runs[runs["budget"] == budget]
    means = df.groupby("optimizer")["runtime_s"].mean().reindex(_ordered_optimizers(df["optimizer"].unique()))
    sur = df.groupby("optimizer")["surrogate_time_s"].mean().reindex(means.index)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(means))
    ax.bar(x, means.values, color="tab:blue", alpha=0.8, label="Total runtime")
    ax.bar(x, sur.values, color="tab:orange", alpha=0.9, label="Surrogate training")
    ax.set_xticks(x); ax.set_xticklabels([LABELS.get(o, o) for o in means.index], rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("Mean runtime per run [s]")
    ax.set_title(f"Computational runtime (budget={budget})")
    ax.legend()
    return _save(fig, "09_runtime_comparison")


# ---------------------------------------------------------------------------
# 12. overshoot vs settling trade-off
# ---------------------------------------------------------------------------
def fig_overshoot_settling(runs, budget):
    set_style()
    df = runs[(runs["budget"] == budget)].copy()
    df = df[pd.to_numeric(df["val_settling_time"], errors="coerce").notna()]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for opt in _ordered_optimizers(df["optimizer"].unique()):
        g = df[df["optimizer"] == opt]
        ax.scatter(pd.to_numeric(g["val_settling_time"]), g["val_overshoot_pct"],
                   s=26, alpha=0.7, label=LABELS.get(opt, opt))
    ax.set_xlabel("Settling time Ts [s] (2% band)")
    ax.set_ylabel("Overshoot [%]")
    ax.set_title(f"Overshoot vs settling-time trade-off (budget={budget})")
    ax.legend(ncol=2, fontsize=7)
    return _save(fig, "10_overshoot_settling_tradeoff")


# ---------------------------------------------------------------------------
# 13. Pareto front (IAE vs control effort)
# ---------------------------------------------------------------------------
def _pareto_front(x, y):
    """Return indices of non-dominated points for minimising both x and y."""
    pts = np.column_stack([x, y])
    n = len(pts)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if (pts[j, 0] <= pts[i, 0] and pts[j, 1] <= pts[i, 1]) and \
               (pts[j, 0] < pts[i, 0] or pts[j, 1] < pts[i, 1]):
                keep[i] = False
                break
    return np.where(keep)[0]


def fig_pareto(dataset, plant_key, budget):
    set_style()
    df = dataset[(dataset["plant"] == plant_key) & (dataset["budget"] == budget)].copy()
    df = df[(df["stable"] == True) & df["iae"].notna() & df["control_effort"].notna()]
    if len(df) < 5:
        return None
    # subsample for clarity
    if len(df) > 4000:
        df = df.sample(4000, random_state=0)
    x = df["iae"].to_numpy(); y = df["control_effort"].to_numpy()
    idx = _pareto_front(x, y)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(x, y, s=8, alpha=0.25, color="tab:blue", label="Evaluated gains")
    order = idx[np.argsort(x[idx])]
    ax.plot(x[order], y[order], "r-o", ms=3, lw=1, label="Pareto front")
    ax.set_xlabel("IAE (tracking error)"); ax.set_ylabel("Control effort ∫|u|dt")
    ax.set_title(f"Pareto trade-off: tracking vs control effort — {plant_key}")
    ax.legend()
    return _save(fig, f"11_pareto_{plant_key}_b{budget}")


# ---------------------------------------------------------------------------
# 15. gain-space 3-D
# ---------------------------------------------------------------------------
def fig_gain_space_3d(dataset, plant_key, budget):
    set_style()
    df = dataset[(dataset["plant"] == plant_key) & (dataset["budget"] == budget)].copy()
    df = df[df["objective"].notna()]
    if len(df) > 5000:
        df = df.sample(5000, random_state=0)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(df["kp"], df["ki"], df["kd"], c=np.log10(df["objective"] + 1e-9),
                    cmap="viridis", s=6, alpha=0.5)
    ax.set_xlabel("Kp"); ax.set_ylabel("Ki"); ax.set_zlabel("Kd")
    ax.set_title(f"Gain-space exploration — {plant_key}")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6); cb.set_label("log10(objective)")
    return _save(fig, f"12_gain_space_3d_{plant_key}_b{budget}")


# ---------------------------------------------------------------------------
# 19/20. Bode and pole-zero
# ---------------------------------------------------------------------------
def fig_bode(plant_key, plant_tf, gains_by_opt, form, dfilt):
    import control as ct
    set_style()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 6))
    w = np.logspace(-2, 3, 500)
    for opt in _ordered_optimizers(gains_by_opt.keys()):
        C = pid_transfer_function(*gains_by_opt[opt], form=form, derivative_filter=dfilt)
        L = C * plant_tf
        mag, phase, omega = ct.frequency_response(L, w)
        a1.semilogx(omega, 20 * np.log10(np.abs(mag)), lw=1.3, label=LABELS.get(opt, opt))
        a2.semilogx(omega, np.angle(mag, deg=True), lw=1.3, label=LABELS.get(opt, opt))
    a1.set_ylabel("Magnitude [dB]"); a2.set_ylabel("Phase [deg]"); a2.set_xlabel("Frequency [rad/s]")
    a1.set_title(f"Open-loop Bode — {plant_key}"); a1.legend(fontsize=6.5, ncol=2)
    return _save(fig, f"13_bode_{plant_key}")


def fig_pole_zero(plant_key, plant_tf, gains_by_opt, form, dfilt):
    set_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.5)
    for opt in _ordered_optimizers(gains_by_opt.keys()):
        C = pid_transfer_function(*gains_by_opt[opt], form=form, derivative_filter=dfilt)
        cl = closed_loop_tf(plant_tf, C)
        poles = np.asarray(cl.poles());
        if poles.size:
            ax.scatter(poles.real, poles.imag, s=30, alpha=0.8, label=LABELS.get(opt, opt))
    ax.set_xlabel("Real"); ax.set_ylabel("Imaginary")
    ax.set_title(f"Closed-loop pole map — {plant_key}")
    ax.legend(fontsize=6.5, ncol=2)
    return _save(fig, f"14_polezero_{plant_key}")


# ---------------------------------------------------------------------------
# 21/22. robustness figures
# ---------------------------------------------------------------------------
def fig_disturbance_rejection(plant_key, plant_tf, gains_by_opt, t, form, dfilt,
                              dist_time=2.0, dist_mag=0.2, ref=1.0):
    from .simulation import simulate_closed_loop_nonlinear
    set_style()
    dist = np.where(t >= dist_time, dist_mag, 0.0)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axhline(ref, ls="--", color="grey", lw=1)
    ax.axvline(dist_time, color="red", ls=":", lw=1, label="Disturbance applied")
    for opt in _ordered_optimizers(gains_by_opt.keys()):
        g = gains_by_opt[opt]
        nl = simulate_closed_loop_nonlinear(plant_tf, g[0], g[1], g[2], t,
                                            derivative_filter=dfilt, ref=ref,
                                            output_disturbance=dist, rng=np.random.default_rng(7))
        ax.plot(t, nl["y"], lw=1.4, label=LABELS.get(opt, opt))
    ax.set_xlabel("Time [s]"); ax.set_ylabel("Output")
    ax.set_title(f"Disturbance rejection — {plant_key}")
    ax.legend(ncol=2, fontsize=7)
    return _save(fig, f"15_disturbance_rejection_{plant_key}")


def fig_robustness_comparison(rob_df, plant_key):
    set_style()
    df = rob_df[rob_df["plant"] == plant_key].copy()
    if df.empty:
        return None
    order = _ordered_optimizers(df["optimizer"].unique())
    metrics = [("param_var_worst_iae", "Worst-case IAE under +/-20% variation"),
               ("noise_iae", "IAE under 2% measurement noise"),
               ("dist_peak_deviation", "Peak deviation under disturbance"),
               ("sat_iae_antiwindup", "IAE under actuator saturation")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (col, title) in zip(axes, metrics):
        vals = [df[df["optimizer"] == o][col].iloc[0] if (df["optimizer"] == o).any() else np.nan for o in order]
        ax.barh(range(len(order)), vals, color="#2a9d8f", alpha=0.85)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([LABELS.get(o, o) for o in order], fontsize=7)
        ax.set_title(title, fontsize=9); ax.invert_yaxis()
    fig.suptitle(f"Robustness comparison — {plant_key}", fontweight="bold")
    return _save(fig, f"16_robustness_comparison_{plant_key}")


# ---------------------------------------------------------------------------
# 14. weight-sensitivity
# ---------------------------------------------------------------------------
def fig_weight_sensitivity(sens_df, plant_key):
    set_style()
    df = sens_df[sens_df["plant"] == plant_key].copy()
    if df.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 4.6))
    configs = list(dict.fromkeys(df["config"]))
    for opt in _ordered_optimizers(df["optimizer"].unique()):
        g = df[df["optimizer"] == opt]
        vals = [g[g["config"] == c]["best_J"].mean() if (g["config"] == c).any() else np.nan for c in configs]
        ax.plot(range(len(configs)), vals, "o-", lw=1.3, label=LABELS.get(opt, opt))
    ax.set_xticks(range(len(configs))); ax.set_xticklabels(configs, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Re-optimised objective J")
    ax.set_title(f"Objective-weight sensitivity — {plant_key}")
    ax.legend(fontsize=7, ncol=2)
    return _save(fig, f"17_weight_sensitivity_{plant_key}")


# ---------------------------------------------------------------------------
# 21. budget sensitivity (100 / 300 / 500)
# ---------------------------------------------------------------------------
def fig_budget_sensitivity(runs, plant_key, budgets=(100, 300, 500)):
    """Mean best objective versus evaluation budget, one line per optimizer."""
    set_style()
    df = runs[(runs["plant"] == plant_key) & (runs["budget"].isin(list(budgets)))].copy()
    df = df[~df["optimizer"].isin(CONVENTIONAL)]
    df = df[df["best_J"].notna()]
    if df.empty:
        return None
    order = _ordered_optimizers(df["optimizer"].unique())
    present = [b for b in budgets if (df["budget"] == b).any()]
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    for opt in order:
        g = df[df["optimizer"] == opt]
        means = [g[g["budget"] == b]["best_J"].mean() for b in present]
        stds = [g[g["budget"] == b]["best_J"].std() for b in present]
        means = np.array(means, dtype=float)
        stds = np.nan_to_num(np.array(stds, dtype=float))
        ax.errorbar(present, means, yerr=stds, marker="o", lw=1.4, ms=4,
                    capsize=3, label=LABELS.get(opt, opt))
    ax.set_xlabel("Evaluation budget (true simulations)")
    ax.set_ylabel("Mean best objective J (+/- 1 std)")
    ax.set_xticks(present)
    ax.set_title(f"Budget sensitivity — {plant_key}")
    ax.legend(fontsize=6.8, ncol=2)
    return _save(fig, f"21_budget_sensitivity_{plant_key}")