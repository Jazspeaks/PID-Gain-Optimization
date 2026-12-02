"""Robustness and generalisation analysis.

Optimised controllers are evaluated *outside* the nominal optimisation setting:
plant-parameter variation (+/-10 %, +/-20 %), measurement noise, output
disturbances, reference changes, actuator saturation and (de)activation of
anti-windup.  Gain and phase margins are computed from the open-loop frequency
response C(jw)G(jw).  These experiments are strictly a *post-hoc* test; the
controllers were optimised on the nominal plant only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import control as ct

from .controller import pid_transfer_function
from .metrics import MetricsResult, compute_metrics
from .simulation import (SimulationResult, closed_loop_tf, max_real_pole,
                         simulate_closed_loop, simulate_closed_loop_nonlinear)

VARIATION_FACTORS = [-0.2, -0.1, 0.1, 0.2]


# ---------------------------------------------------------------------------
def scaled_params(spec, factor: float) -> dict:
    """Scale the plant's physical parameters by (1+factor).

    Numeric scalars are multiplied; a ``poles`` list is scaled elementwise
    (moving all poles proportionally).  ``pade_order`` is left untouched.
    """
    out = {}
    for k, v in spec.params.items():
        if k in ("pade_order",):
            out[k] = v
        elif k == "poles":
            out[k] = tuple(np.asarray(v, float) * (1.0 + factor))
        elif isinstance(v, (int, float)):
            out[k] = float(v) * (1.0 + factor)
        else:
            out[k] = v
    return out


def gain_phase_margins(plant_tf, gains, form, dfilt):
    """Gain margin [dB] and phase margin [deg] of the open loop C(s)G(s)."""
    kp, ki, kd = float(gains[0]), float(gains[1]), float(gains[2])
    C = pid_transfer_function(kp, ki, kd, form=form, derivative_filter=dfilt)
    L = C * plant_tf
    try:
        gm, pm, wg, wp = ct.margin(L)
        gm_db = 20 * np.log10(gm) if np.isfinite(gm) and gm > 0 else np.inf
        pm_deg = float(pm) if np.isfinite(pm) else np.nan
        return float(gm_db), pm_deg
    except Exception:
        return np.nan, np.nan


def _closed_loop_stability(plant_tf, gains, form, dfilt):
    C = pid_transfer_function(gains[0], gains[1], gains[2], form=form, derivative_filter=dfilt)
    cl = closed_loop_tf(plant_tf, C)
    mrp = max_real_pole(cl)
    return bool(np.isfinite(mrp) and mrp < -1e-9), mrp


def _metrics_from_nonlinear(nl: dict, stable: bool, mrp: float) -> MetricsResult:
    sim = SimulationResult(t=nl["t"], y=nl["y"], u=nl["u"], r=nl["r"],
                           stable=stable, max_real_pole=mrp,
                           finite=bool(np.all(np.isfinite(nl["y"]))))
    return compute_metrics(sim)


# ---------------------------------------------------------------------------
def evaluate_robustness(spec, gains, t, cfg, form="filtered", dfilt=0.05,
                        ref_amp=1.0, noise_std=0.02, sat_limit=2.0,
                        dist_time=2.0, dist_mag=0.2) -> dict:
    """Run the full robustness battery for one controller on one plant."""
    kp, ki, kd = float(gains[0]), float(gains[1]), float(gains[2])
    rng = np.random.default_rng(12345)

    # nominal
    C = pid_transfer_function(kp, ki, kd, form=form, derivative_filter=dfilt)
    nom = compute_metrics(simulate_closed_loop(spec.tf, C, t, ref_amp))
    gm_db, pm_deg = gain_phase_margins(spec.tf, gains, form, dfilt)

    # parameter variation (LTI, exact)
    var_iae, var_stable, var_J = [], [], []
    for f in VARIATION_FACTORS:
        tf_v = spec.with_params(scaled_params(spec, f))
        try:
            Cv = pid_transfer_function(kp, ki, kd, form=form, derivative_filter=dfilt)
            m = compute_metrics(simulate_closed_loop(tf_v, Cv, t, ref_amp))
            var_stable.append(m.stable)
            var_iae.append(m.iae if m.iae is not None else np.inf)
        except Exception:
            var_stable.append(False)
            var_iae.append(np.inf)
    worst_var_iae = float(np.max(var_iae)) if var_iae else np.nan
    var_stability_rate = float(np.mean(var_stable))

    nominal_gains = {"kp": kp, "ki": ki, "kd": kd}

    # measurement noise (nonlinear)
    stable0, mrp0 = _closed_loop_stability(spec.tf, gains, form, dfilt)
    nl_noise = simulate_closed_loop_nonlinear(
        spec.tf, kp, ki, kd, t, derivative_filter=dfilt, ref=ref_amp,
        meas_noise_std=noise_std * abs(ref_amp), rng=np.random.default_rng(1))
    m_noise = _metrics_from_nonlinear(nl_noise, stable0, mrp0)

    # output/load disturbance: step applied at dist_time
    dist = np.where(t >= dist_time, dist_mag, 0.0)
    nl_dist = simulate_closed_loop_nonlinear(
        spec.tf, kp, ki, kd, t, derivative_filter=dfilt, ref=ref_amp,
        output_disturbance=dist, rng=np.random.default_rng(2))
    m_dist = _metrics_from_nonlinear(nl_dist, stable0, mrp0)
    # recovery: peak excursion from reference after disturbance and final error
    post = t >= dist_time
    dist_peak_dev = float(np.max(np.abs(nl_dist["y"][post] - ref_amp))) if post.any() else np.nan
    dist_final_err = float(abs(nl_dist["y"][-1] - ref_amp))

    # reference change: +1 then -1 at mid-horizon
    mid = len(t) // 2
    ref_seq = np.ones(len(t)); ref_seq[mid:] = -1.0
    nl_ref = simulate_closed_loop_nonlinear(
        spec.tf, kp, ki, kd, t, derivative_filter=dfilt, ref=ref_seq,
        rng=np.random.default_rng(3))
    m_ref = _metrics_from_nonlinear(nl_ref, stable0, mrp0)

    # actuator saturation + anti-windup on/off
    nl_sat = simulate_closed_loop_nonlinear(
        spec.tf, kp, ki, kd, t, derivative_filter=dfilt, ref=ref_amp,
        u_min=-sat_limit, u_max=sat_limit, anti_windup=True, rng=np.random.default_rng(4))
    m_sat = _metrics_from_nonlinear(nl_sat, stable0, mrp0)
    nl_sat_off = simulate_closed_loop_nonlinear(
        spec.tf, kp, ki, kd, t, derivative_filter=dfilt, ref=ref_amp,
        u_min=-sat_limit, u_max=sat_limit, anti_windup=False, rng=np.random.default_rng(4))
    m_sat_off = _metrics_from_nonlinear(nl_sat_off, stable0, mrp0)
    sat_fraction = float(np.mean(nl_sat["saturated"]))

    return {
        "nominal_J_stable": nom.stable,
        "nominal_iae": nom.iae,
        "nominal_overshoot_pct": nom.overshoot_pct,
        "nominal_settling_time": nom.settling_time,
        "gain_margin_db": gm_db,
        "phase_margin_deg": pm_deg,
        "param_var_stability_rate": var_stability_rate,
        "param_var_worst_iae": worst_var_iae,
        "param_var_iae_ratio": (worst_var_iae / nom.iae) if (nom.iae and nom.iae > 0) else np.nan,
        "noise_iae": m_noise.iae,
        "noise_control_variation": m_noise.control_variation,
        "dist_peak_deviation": dist_peak_dev,
        "dist_final_error": dist_final_err,
        "dist_iae": m_dist.iae,
        "refchange_iae": m_ref.iae,
        "sat_iae_antiwindup": m_sat.iae,
        "sat_iae_no_antiwindup": m_sat_off.iae,
        "sat_fraction": sat_fraction,
        "gains": nominal_gains,
    }


def best_gains_per_optimizer(runs: pd.DataFrame, plant_key: str, budget: int | None = None) -> dict:
    """Return the minimum-J gain set per optimizer for a plant."""
    df = runs[runs["plant"] == plant_key]
    if budget is not None:
        df = df[df["budget"] == budget]
    out = {}
    for opt, g in df.groupby("optimizer"):
        i = g["best_J"].idxmin()
        out[opt] = np.array([g.loc[i, "best_kp"], g.loc[i, "best_ki"], g.loc[i, "best_kd"]])
    return out


def run_robustness(runs: pd.DataFrame, cfg: dict, plant_keys: list[str],
                   budget: int | None = None) -> pd.DataFrame:
    """Evaluate robustness for the best controller of each optimizer/plant."""
    from .experiment import simulation_setup
    from .plants import build_plants

    t, ref, form, dfilt, _ = simulation_setup(cfg)
    plants = build_plants()
    records = []
    for plant_key in plant_keys:
        spec = plants[plant_key]
        gains_by_opt = best_gains_per_optimizer(runs, plant_key, budget)
        for opt, gains in gains_by_opt.items():
            try:
                rec = evaluate_robustness(spec, gains, t, cfg, form=form, dfilt=dfilt,
                                          ref_amp=ref)
            except Exception as exc:  # pragma: no cover
                continue
            rec = {"plant": plant_key, "optimizer": opt, **rec}
            records.append(rec)
    return pd.DataFrame(records)