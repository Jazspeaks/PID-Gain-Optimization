"""Closed-loop simulation and stability analysis (linear LTI)."""

from __future__ import annotations

from dataclasses import dataclass

import control as ct
import numpy as np


def _outputs(resp) -> np.ndarray:
    """Extract a 1-D output array from a python-control TimeResponseData."""
    out = resp.outputs if hasattr(resp, "outputs") else resp[1]
    out = np.asarray(out, dtype=float)
    return out.squeeze()


def closed_loop_tf(plant: ct.TransferFunction,
                   controller: ct.TransferFunction) -> ct.TransferFunction:
    """Return the negative-unity-feedback closed-loop transfer function C*G/(1+C*G)."""
    return ct.feedback(controller * plant, 1)


@dataclass
class SimulationResult:
    """Result of a closed-loop step simulation."""

    t: np.ndarray
    y: np.ndarray
    u: np.ndarray
    r: np.ndarray
    stable: bool
    max_real_pole: float
    finite: bool

    @property
    def error(self) -> np.ndarray:
        return self.r - self.y


def max_real_pole(sys: ct.TransferFunction) -> float:
    """Maximum real part of the poles of *sys* (the closed-loop system)."""
    poles = ct.poles(sys)
    if poles.size == 0:
        return -np.inf
    return float(np.max(np.real(poles)))


def is_stable(sys: ct.TransferFunction, tol: float = 1e-9) -> bool:
    """Return True if every pole has strictly negative real part."""
    mrp = max_real_pole(sys)
    return np.isfinite(mrp) and mrp < -tol


def simulate_closed_loop(plant: ct.TransferFunction,
                         controller: ct.TransferFunction,
                         t: np.ndarray,
                         ref_amplitude: float = 1.0) -> SimulationResult:
    """Simulate the closed-loop unit step response and record y, u, e.

    Parameters
    ----------
    plant, controller : python-control transfer functions (C must be proper so
        that the control signal can be recovered; the filtered PID is proper).
    t : simulation time vector.
    ref_amplitude : step reference amplitude.

    Returns
    -------
    SimulationResult with time, output, control signal, reference, closed-loop
    stability flag, max real part of closed-loop poles, and a finite-values flag.
    """
    r = np.full_like(t, float(ref_amplitude), dtype=float)
    sys_cl = closed_loop_tf(plant, controller)
    mrp = max_real_pole(sys_cl)
    stable = np.isfinite(mrp) and mrp < -1e-9

    try:
        with np.errstate(all="ignore"):
            y_resp = ct.forced_response(sys_cl, T=t, U=r, squeeze=True)
            y = _outputs(y_resp)
            e = r - y
            # Control signal u = C * e.  Controller must be proper.
            u_resp = ct.forced_response(controller, T=t, U=e, squeeze=True)
            u = _outputs(u_resp)
    except Exception:
        nan = np.full_like(t, np.nan, dtype=float)
        return SimulationResult(t, nan, nan, r, stable, mrp, finite=False)

    finite = bool(np.all(np.isfinite(y)) and np.all(np.isfinite(u)))
    return SimulationResult(t, y, u, r, stable, mrp, finite)


# ---------------------------------------------------------------------------
# Nonlinear (time-stepping) simulation for robustness experiments
# ---------------------------------------------------------------------------
def simulate_closed_loop_nonlinear(plant: ct.TransferFunction,
                                   kp: float, ki: float, kd: float,
                                   t: np.ndarray,
                                   derivative_filter: float = 0.05,
                                   ref: np.ndarray | float = 1.0,
                                   u_min: float = -np.inf,
                                   u_max: float = np.inf,
                                   anti_windup: bool = True,
                                   meas_noise_std: float = 0.0,
                                   output_disturbance: np.ndarray | None = None,
                                   rng: np.random.Generator | None = None) -> dict:
    """Discrete-time simulation of a filtered PID with real-world effects.

    Implements the practical PID

        u(t) = Kp e + I + Kd * de_f/dt             (derivative filter Tf)
        dI/dt = Ki e   (suspended by conditional anti-windup when saturated)

    and steps the (rational) plant in state-space form using zero-order-hold
    discretisation.  Actuator saturation, measurement noise and an additive
    output (load) disturbance are supported.

    Returns a dict with keys ``t, y, u, r, saturated``.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    dt = float(t[1] - t[0])
    n = t.size
    A, B, C, D = ct.ssdata(ct.tf2ss(plant))
    Ad, Bd, Cd, Dd = _discretize(A, B, C, D, dt)

    r_arr = np.full(n, float(ref), dtype=float) if np.isscalar(ref) else np.asarray(ref, float)
    x = np.zeros((A.shape[0], 1))
    I = 0.0
    de_f = 0.0

    y_hist = np.zeros(n)
    u_hist = np.zeros(n)
    sat_hist = np.zeros(n, dtype=bool)

    alpha = dt / (derivative_filter + dt)  # first-order filter coefficient

    prev_e = 0.0
    for k in range(n):
        # measurement (with optional noise)
        y_true = float(np.asarray(Cd @ x).squeeze())
        if output_disturbance is not None:
            y_true += float(output_disturbance[k])
        y_meas = y_true + (meas_noise_std * rng.standard_normal() if meas_noise_std > 0 else 0.0)

        e = r_arr[k] - y_meas
        if k == 0:
            # Reproduce the continuous filtered-derivative "kick" of a reference
            # step at t=0 so that this discretisation agrees with the exact LTI
            # transfer-function simulation used for nominal evaluation.
            de_f = r_arr[0] / derivative_filter
        else:
            de = (e - prev_e) / dt
            de_f = de_f + alpha * (de - de_f)

        u_unsat = kp * e + I + kd * de_f
        u = min(max(u_unsat, u_min), u_max)
        saturated = (u != u_unsat)
        sat_hist[k] = saturated

        # integral with conditional anti-windup
        if not (anti_windup and saturated):
            I += ki * e * dt

        y_hist[k] = y_true
        u_hist[k] = u
        prev_e = e

        # plant state update with ZOH (input held at u over [k, k+1))
        x = Ad @ x + Bd * u

    return {"t": t, "y": y_hist, "u": u_hist, "r": r_arr, "saturated": sat_hist}


def _discretize(A, B, C, D, dt: float):
    """Zero-order-hold discretisation of a continuous state-space model."""
    from scipy.signal import cont2discrete
    Ad, Bd, Cd, Dd, _ = cont2discrete((A, B, C, D), dt, method="zoh")
    return np.asarray(Ad), np.asarray(Bd), np.asarray(Cd), np.asarray(Dd)


def _zoh(A: np.ndarray, dt: float) -> np.ndarray:
    """Zero-order-hold state transition matrix exp(A*dt)."""
    from scipy.linalg import expm
    return expm(A * dt)


def open_loop_step_response(plant: ct.TransferFunction, t: np.ndarray,
                            delay: float = 0.0) -> np.ndarray:
    """Exact open-loop unit-step response, optionally with a pure input delay.

    When ``delay == 0`` the analytic LTI step response is used.  When a pure
    transport delay is present the rational plant is stepped with a zero-order
    hold and the input is delayed by ``round(delay/dt)`` samples, giving the
    *exact* delayed response (used for Ziegler-Nichols reaction-curve fitting so
    that the Pade approximation does not bias the identification).
    """
    t = np.asarray(t, dtype=float)
    if delay <= 0:
        resp = ct.step_response(plant, T=t)
        return _outputs(resp)

    dt = float(t[1] - t[0])
    A, B, C, D = ct.ssdata(ct.tf2ss(plant))
    Ad, Bd, Cd, Dd = _discretize(A, B, C, D, dt)
    n = t.size
    nd = int(round(delay / dt))
    u_del = np.zeros(n)
    if nd < n:
        u_del[nd:] = 1.0
    x = np.zeros((A.shape[0], 1))
    y = np.zeros(n)
    for k in range(n):
        y[k] = float(np.asarray(Cd @ x).squeeze() + np.asarray(Dd).squeeze() * u_del[k])
        x = Ad @ x + Bd * u_del[k]
    return y