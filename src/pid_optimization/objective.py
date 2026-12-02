"""Multi-criteria scalar objective for PID gain optimisation.

The objective combines normalised tracking error, overshoot, settling time,
steady-state error and control effort into a single scalar, with explicit
penalties for unstable / non-convergent responses and physically unreasonable
control signals.

Normalised terms
----------------
Let ``A`` be the reference amplitude and ``T`` the simulation horizon.

    IAE_n     = IAE / (|A| * T)                 in [0, ~1]  (mean abs. error)
    OS_term   = max(0, OS% - OS_tol) / 100      fraction of overshoot above tol.
    Ts_n      = Ts / T                          if settled, else 1.0 (worst case)
    Ess_term  = |Ess| / |A|
    Effort_n  = ∫|u| dt / (|A| * T)             mean control amplitude (in units of A)

The weighted objective is

    J = w_iae * IAE_n + w_os * OS_term + w_ts * Ts_n
        + w_ess * Ess_term + w_eff * Effort_n

Weights (default): IAE 1.0, OS 0.6, Ts 0.4, Ess 1.0, effort 0.1.  Tracking
error (IAE) is the primary objective; steady-state accuracy is weighted equally
strongly because a controller that tracks fast but leaves offset is not
acceptable; overshoot and settling receive moderate weight to shape the
transient; control effort is lightly weighted to regularise the solution and
discourage excessively aggressive gains without dominating the trade-off.

Penalties
---------
Unstable, non-finite, or non-convergent responses receive

    J = instability_penalty + min(max|y|, 1e4) + effort_penalty

so the optimiser is steered away from such regions but the landscape is not
completely flat.  A quadratic soft penalty is added for excessively large
control signals to keep solutions physically plausible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .controller import pid_transfer_function
from .metrics import compute_metrics
from .simulation import simulate_closed_loop


@dataclass
class ObjectiveConfig:
    weights: dict
    overshoot_tolerance_pct: float = 5.0
    instability_penalty: float = 1.0e4
    u_soft_limit: float = 500.0       # control-signal soft limit for extra penalty
    u_penalty_weight: float = 0.01


def default_objective_config() -> ObjectiveConfig:
    return ObjectiveConfig(
        weights={"iae": 1.0, "overshoot": 0.6, "settling": 0.4,
                 "ess": 1.0, "effort": 0.1},
        overshoot_tolerance_pct=5.0,
        instability_penalty=1.0e4,
    )


class StepResponseObjective:
    """Callable scalar objective for a fixed plant and simulation setup.

    Calling ``objective([kp, ki, kd])`` returns the scalar J.  Each call runs
    one *true* closed-loop simulation whose cost must be counted against the
    optimisation budget by the caller (see :class:`experiment.BudgetedObjective`).
    """

    def __init__(self, plant_tf, t: np.ndarray, ref_amplitude: float,
                 controller_form: str, derivative_filter: float,
                 cfg: ObjectiveConfig):
        self.plant_tf = plant_tf
        self.t = np.asarray(t, dtype=float)
        self.T = float(self.t[-1] - self.t[0]) if self.t.size > 1 else 1.0
        self.ref_amplitude = float(ref_amplitude)
        self.controller_form = controller_form
        self.derivative_filter = derivative_filter
        self.cfg = cfg

    # ------------------------------------------------------------------
    def _metrics_and_sim(self, gains: np.ndarray):
        kp, ki, kd = (float(g) for g in gains)
        C = pid_transfer_function(kp, ki, kd, form=self.controller_form,
                                  derivative_filter=self.derivative_filter)
        sim = simulate_closed_loop(self.plant_tf, C, self.t, self.ref_amplitude)
        met = compute_metrics(sim, settling_tol=0.02)
        return met, sim

    def evaluate(self, gains: np.ndarray) -> tuple[float, dict, dict]:
        """Return (J, metrics_dict, extra_info)."""
        gains = np.asarray(gains, dtype=float)
        met, sim = self._metrics_and_sim(gains)
        A = abs(self.ref_amplitude) if self.ref_amplitude != 0 else 1.0
        T = self.T

        if (not met.stable) or (not sim.finite) or met.iae is None:
            # instability / divergence penalty with a bounded magnitude cue
            max_abs_y = None
            if sim.finite and np.all(np.isfinite(sim.y)):
                max_abs_y = float(np.max(np.abs(sim.y)))
            div = 0.0 if max_abs_y is None else min(max_abs_y, 1.0e4)
            J = self.cfg.instability_penalty + div
            info = {"gains": gains.tolist(), "penalized": True}
            return float(J), met.to_dict(), info

        w = self.cfg.weights
        iae_n = met.iae / (A * T)
        ts_n = (met.settling_time / T) if met.settling_time is not None else 1.0
        os_excess = max(0.0, (met.overshoot_pct or 0.0) - self.cfg.overshoot_tolerance_pct) / 100.0
        ess_term = abs(met.steady_state_error) / A
        effort_n = met.control_effort / (A * T)

        J = (w["iae"] * iae_n + w["overshoot"] * os_excess + w["settling"] * ts_n
             + w["ess"] * ess_term + w["effort"] * effort_n)

        # soft penalty for physically unreasonable control signals
        u_peak = float(np.max(np.abs(sim.u))) if sim.u.size else 0.0
        if u_peak > self.cfg.u_soft_limit:
            J += self.cfg.u_penalty_weight * (u_peak - self.cfg.u_soft_limit) / self.cfg.u_soft_limit

        if met.settling_time is None:
            # stable but did not settle within horizon: strong (but finite) cue
            J += 2.0

        info = {"gains": gains.tolist(), "penalized": False, "u_peak": u_peak}
        return float(J), met.to_dict(), info

    def __call__(self, gains: np.ndarray) -> float:
        return self.evaluate(gains)[0]