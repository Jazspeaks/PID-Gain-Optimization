"""Performance metrics for closed-loop step responses.

All metrics are computed from a simulated time response ``(t, y, u, r)``.
Where a metric is undefined (e.g. settling time of a non-settling or unstable
response) the value is ``None`` so that downstream code never reports a
misleading number.  The objective function penalises such responses explicitly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .simulation import SimulationResult


@dataclass
class MetricsResult:
    """Container of scalar performance metrics for one simulation."""

    stable: bool
    settled: bool
    rise_time: float | None
    settling_time: float | None
    peak_time: float | None
    overshoot_pct: float | None
    steady_state_error: float | None
    iae: float | None
    ise: float | None
    itae: float | None
    itse: float | None
    rmse: float | None
    control_effort: float | None
    control_variation: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def _trapz(y: np.ndarray, t: np.ndarray) -> float:
    return float(np.trapezoid(y, t)) if hasattr(np, "trapezoid") else float(np.trapz(y, t))


def compute_metrics(sim: SimulationResult, settling_tol: float = 0.02) -> MetricsResult:
    """Compute transient and steady-state metrics from a simulation result.

    Definitions
    -----------
    The reference amplitude ``A = r[0]``.  All transient thresholds are relative
    to ``A``.

    * Rise time  : 10 % -> 90 % crossing time of the output toward ``A``.
    * Peak time  : time of the maximum output (only if overshoot > 0).
    * Overshoot  : ``max(0, (max(y) - A) / A) * 100`` in percent.
    * Settling   : smallest ``Ts`` such that ``|y - A| <= tol*|A|`` for all
                   ``t >= Ts`` (2 % band by default).  ``None`` if the response
                   does not settle within the horizon.
    * Steady-state error : ``A - mean(y over final 10 % of the horizon)``.
    * IAE/ISE/ITAE/ITSE/RMSE : integrals / root-mean-square of the tracking
      error ``e = r - y`` (trapezoidal rule).
    * Control effort : ``∫|u| dt``; control variation : ``∑|Δu|``.
    """
    t = np.asarray(sim.t, dtype=float)
    y = np.asarray(sim.y, dtype=float)
    u = np.asarray(sim.u, dtype=float)
    r = np.asarray(sim.r, dtype=float)

    if not sim.finite or not np.all(np.isfinite(y)) or not np.all(np.isfinite(u)):
        return MetricsResult(
            stable=bool(sim.stable), settled=False,
            rise_time=None, settling_time=None, peak_time=None,
            overshoot_pct=None, steady_state_error=None,
            iae=None, ise=None, itae=None, itse=None, rmse=None,
            control_effort=None, control_variation=None,
        )

    A = float(r[0]) if r.size and r[0] != 0 else 1.0
    e = r - y
    absA = abs(A)

    # --- steady state (mean of final 10 %) ---
    n_tail = max(1, int(0.1 * t.size))
    y_ss = float(np.mean(y[-n_tail:]))
    ess = float(A - y_ss)

    # --- rise time (10% -> 90%) ---
    y10 = 0.1 * A
    y90 = 0.9 * A
    direction = np.sign(A)

    def _cross(level: float) -> float | None:
        rel = (y - 0.0) * direction
        lvl = level * direction
        idx = np.where(rel >= lvl)[0]
        return float(t[idx[0]]) if idx.size else None

    t10 = _cross(0.1)
    t90 = _cross(0.9)
    if t10 is not None and t90 is not None and t90 >= t10:
        rise_time: float | None = t90 - t10
    else:
        rise_time = None

    # --- overshoot & peak time ---
    if direction > 0:
        peak_idx = int(np.argmax(y))
        y_peak = float(y[peak_idx])
        os_pct = max(0.0, (y_peak - A) / absA * 100.0)
    else:
        peak_idx = int(np.argmin(y))
        y_peak = float(y[peak_idx])
        os_pct = max(0.0, (A - y_peak) / absA * 100.0)
    overshoot = os_pct
    peak_time = float(t[peak_idx]) if os_pct > 1e-9 else None

    # --- settling time (2 % band) ---
    band = settling_tol * absA
    outside = np.where(np.abs(y - A) > band)[0]
    if outside.size == 0:
        settling_time: float | None = 0.0
        settled = True
    elif outside[-1] >= t.size - 1:
        settling_time = None  # did not settle within horizon
        settled = False
    else:
        settling_time = float(t[outside[-1] + 1])
        settled = True

    # --- integral error metrics ---
    ae = np.abs(e)
    se = e ** 2
    iae = _trapz(ae, t)
    ise = _trapz(se, t)
    itae = _trapz(t * ae, t)
    itse = _trapz(t * se, t)
    rmse = float(np.sqrt(np.mean(se)))

    # --- control effort ---
    control_effort = _trapz(np.abs(u), t)
    control_variation = float(np.sum(np.abs(np.diff(u))))

    return MetricsResult(
        stable=bool(sim.stable),
        settled=settled,
        rise_time=rise_time,
        settling_time=settling_time,
        peak_time=peak_time,
        overshoot_pct=overshoot,
        steady_state_error=ess,
        iae=iae, ise=ise, itae=itae, itse=itse, rmse=rmse,
        control_effort=control_effort,
        control_variation=control_variation,
    )


#: Metric names exported to the dataset (order matters for CSV columns).
METRIC_FIELDS = [
    "rise_time", "settling_time", "peak_time", "overshoot_pct",
    "steady_state_error", "iae", "ise", "itae", "itse", "rmse",
    "control_effort", "control_variation",
]