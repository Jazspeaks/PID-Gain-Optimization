"""PID controller construction and conventional tuning rules."""

from __future__ import annotations

from dataclasses import dataclass

import control as ct
import numpy as np


def pid_transfer_function(kp: float, ki: float, kd: float,
                          form: str = "ideal",
                          derivative_filter: float = 0.05) -> ct.TransferFunction:
    """Build a continuous-time PID controller transfer function C(s).

    Parameters
    ----------
    kp, ki, kd : proportional, integral and derivative gains.
    form : ``"ideal"`` gives the textbook parallel form

            C(s) = Kp + Ki/s + Kd*s = (Kd s^2 + Kp s + Ki) / s,

        ``"filtered"`` gives the practical form with a first-order derivative
        filter of time constant *derivative_filter*:

            C(s) = Kp + Ki/s + Kd*s/(Tf s + 1)

        The filter prevents unbounded amplification of high-frequency noise
        that the ideal derivative would otherwise produce.
    derivative_filter : Tf in seconds, only used for the filtered form.

    Returns
    -------
    python-control ``TransferFunction``.

    Notes
    -----
    Negative unity feedback is assumed when the controller is combined with a
    plant (see :mod:`simulation`).
    """
    kp, ki, kd = float(kp), float(ki), float(kd)
    if form == "ideal":
        num = [kd, kp, ki]
        den = [1.0, 0.0]
    elif form == "filtered":
        Tf = float(derivative_filter)
        if Tf <= 0:
            raise ValueError("derivative_filter time constant must be > 0.")
        # Common denominator s*(Tf s + 1)
        num = [kp * Tf + kd, kp + ki * Tf, ki]
        den = [Tf, 1.0, 0.0]
    else:
        raise ValueError(f"Unknown PID form: {form!r}")
    # Trim leading zeros so that kd=0 (or kp*Tf+kd=0) does not create a
    # non-proper numerator with leading zeros.
    num = np.atleast_1d(np.asarray(num, dtype=float))
    nz = np.nonzero(num)[0]
    num = num[nz[0]:] if nz.size else np.array([0.0])
    return ct.tf(list(num), den)


@dataclass
class ZNResult:
    """Ziegler-Nichols tuning outcome."""

    applicable: bool
    method: str
    kp: float = 0.0
    ki: float = 0.0
    kd: float = 0.0
    reason: str = ""
    fitted: dict | None = None


def ziegler_nichols_open_loop(plant: ct.TransferFunction,
                              dt: float = 0.01, t_end: float = 60.0,
                              delay: float = 0.0) -> ZNResult:
    """Ziegler-Nichols *reaction-curve* (open-loop) PID tuning.

    Simulate a unit step through the plant (with its exact pure delay when
    *delay* > 0), fit a first-order-plus-dead-time model using the two-point
    (28.3 %, 63.2 %) method, and apply the classic reaction-curve PID rules:

        Kp = 1.2 * T / (K * L),   Ti = 2 * L,   Td = 0.5 * L

    with Ki = Kp / Ti and Kd = Kp * Td.

    The method is only applicable to plants whose open-loop step response is
    S-shaped, monotonic and stable (no integrator, no oscillation).  Otherwise a
    non-applicable result is returned with an explanatory reason.
    """
    from .simulation import open_loop_step_response

    t = np.arange(0.0, t_end, dt)
    try:
        y = open_loop_step_response(plant, t, delay=delay)
    except Exception as exc:  # pragma: no cover - defensive
        return ZNResult(False, "reaction_curve", reason=f"simulation failed: {exc}")

    y0 = y[0]
    yf = y[-1]
    if not np.isfinite(yf) or abs(yf - y0) < 1e-9:
        return ZNResult(False, "reaction_curve", reason="zero or non-finite DC gain")

    # Reject oscillatory / non-monotonic responses (not S-shaped).
    dy = np.diff(y)
    if np.any(dy < -1e-6 * abs(yf - y0)):
        return ZNResult(False, "reaction_curve",
                        reason="open-loop response is non-monotonic (not S-shaped); "
                               "reaction-curve method not applicable")

    span = yf - y0
    y28 = y0 + 0.283 * span
    y63 = y0 + 0.632 * span

    def _first_cross(level: float) -> float | None:
        idx = np.where((y - y0) * np.sign(span) >= (level - y0) * np.sign(span))[0]
        return t[idx[0]] if idx.size else None

    t28 = _first_cross(y28)
    t63 = _first_cross(y63)
    if t28 is None or t63 is None:
        return ZNResult(False, "reaction_curve",
                        reason="could not identify 28.3%/63.2% points")
    if t63 <= t28:
        return ZNResult(False, "reaction_curve", reason="degenerate time points")

    # Two-point identification:  T = 1.5*(t63 - t28),  L = 1.5*(t28 - t63/3)
    T = 1.5 * (t63 - t28)
    L = 1.5 * (t28 - t63 / 3.0)
    K = yf - y0
    if L <= 1e-6:
        return ZNResult(False, "reaction_curve",
                        reason="apparent dead time <= 0; reaction-curve method not applicable",
                        fitted={"K": K, "T": T, "L": L})

    kp = 1.2 * T / (K * L)
    ti = 2.0 * L
    td = 0.5 * L
    ki = kp / ti
    kd = kp * td
    return ZNResult(True, "reaction_curve", kp=kp, ki=ki, kd=kd,
                    fitted={"K": K, "T": T, "L": L})


def manual_baseline_gains() -> dict[str, float]:
    """A reasonable hand-selected PID gains baseline.

    Chosen by engineering judgement for a unit-DC-gain plant: moderate
    proportional action for acceptable speed, modest integral action to remove
    steady-state error, and light derivative action for damping.  It is
    intentionally NOT optimized; it represents a typical engineer's first guess.
    """
    return {"kp": 5.0, "ki": 3.0, "kd": 1.0}