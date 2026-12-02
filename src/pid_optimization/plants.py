"""Benchmark plant models (dynamic systems under control).

Each plant is described by a :class:`PlantSpec` that stores both the nominal
transfer function and a *parametric factory* so that parameter-variation
experiments (robustness testing) can rebuild the plant with perturbed physics.

All plants are open-loop stable and strictly proper.  Every model is a
continuous-time, linear, time-invariant system.  The first-order-plus-dead-time
(FOPDT) model contains a pure time delay which is represented using a Pade
approximation (documented per-plant); the approximation is rational and is
therefore compatible with linear closed-loop analysis, at the cost of an exact
representation of the delay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import control as ct
import numpy as np


def _trim(num: np.ndarray) -> list[float]:
    """Remove leading zeros from a numerator coefficient array (descending powers)."""
    num = np.atleast_1d(np.asarray(num, dtype=float))
    nz = np.nonzero(num)[0]
    if nz.size == 0:
        return [0.0]
    return list(num[nz[0]:])


@dataclass
class PlantSpec:
    """Container for a benchmark plant.

    Parameters
    ----------
    key : unique short identifier used in filenames and tables.
    name : human readable name.
    description : physical / engineering interpretation.
    notes : modeling assumptions, sources and limitations.
    factory : callable mapping a parameter dict -> python-control TransferFunction.
    params : nominal physical parameters passed to *factory*.
    bounds_override : optional per-plant gain search bounds.
    """

    key: str
    name: str
    description: str
    notes: str
    factory: Callable[[dict], ct.TransferFunction]
    params: dict = field(default_factory=dict)
    bounds_override: dict | None = None
    delay_free_factory: Callable[[dict], ct.TransferFunction] | None = None

    @property
    def tf(self) -> ct.TransferFunction:
        return self.factory(self.params)

    @property
    def tf_delay_free(self) -> ct.TransferFunction:
        """Rational plant without the pure delay (for exact-delay identification)."""
        if self.delay_free_factory is not None:
            return self.delay_free_factory(self.params)
        return self.factory(self.params)

    @property
    def time_delay(self) -> float:
        """Exact pure time delay in seconds (0 for rational plants)."""
        return float(self.params.get("delay", 0.0))

    def with_params(self, overrides: dict) -> ct.TransferFunction:
        """Rebuild the plant with a subset of parameters replaced."""
        merged = {**self.params, **overrides}
        return self.factory(merged)


# ---------------------------------------------------------------------------
# Plant factories
# ---------------------------------------------------------------------------
def _g1_factory(p: dict) -> ct.TransferFunction:
    """Second-order, critically damped: G(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)."""
    wn, zeta = p["wn"], p["zeta"]
    return ct.tf([wn ** 2], [1.0, 2.0 * zeta * wn, wn ** 2])


def _g2_factory(p: dict) -> ct.TransferFunction:
    """Second-order, underdamped: same structure, low damping ratio."""
    wn, zeta = p["wn"], p["zeta"]
    return ct.tf([wn ** 2], [1.0, 2.0 * zeta * wn, wn ** 2])


def _g3_factory(p: dict) -> ct.TransferFunction:
    """Third-order system G(s) = K / ((s+p1)(s+p2)(s+p3)), K = p1*p2*p3 (unit DC gain)."""
    poles = np.asarray(p["poles"], dtype=float)
    K = float(np.prod(poles))
    den = np.poly(-poles)  # poles located at -p1, -p2, -p3 (stable)
    return ct.tf([K], _trim(den))


def _g4_factory(p: dict) -> ct.TransferFunction:
    """First-order-plus-dead-time G(s) = e^{-L s} / (tau s + 1) via Pade approx."""
    tau, L, order = p["tau"], p["delay"], p["pade_order"]
    base = ct.tf([1.0], [tau, 1.0])
    pn, pd = ct.pade(L, order)
    return base * ct.tf(pn, pd)


def _g5_factory(p: dict) -> ct.TransferFunction:
    """DC motor speed model: G(s) = K / ((J s + b)(L s + R) + K^2)."""
    J, b, K, R, L = p["J"], p["b"], p["K"], p["R"], p["L"]
    num = [K]
    # (J s + b)(L s + R) + K^2
    den = list(np.polymul([J, b], [L, R]))
    den[-1] += K ** 2
    return ct.tf(_trim(num), _trim(den))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def build_plants() -> dict[str, PlantSpec]:
    """Return an ordered dict of all benchmark plants."""
    plants: dict[str, PlantSpec] = {}

    plants["second_order_critically_damped"] = PlantSpec(
        key="second_order_critically_damped",
        name="G1: Second-order critically damped",
        description=(
            "Double pole at s = -1. A standard benchmark with no open-loop "
            "oscillation; closed-loop PID must trade fast rise time against "
            "overshoot.  Used as the primary baseline plant from the original "
            "project brief."
        ),
        notes=(
            "G(s) = 1/(s^2 + 2s + 1), zeta = 1, wn = 1 rad/s, unit DC gain. "
            "Represents a well-behaved position servo.  Assumed parameters."
        ),
        factory=_g1_factory,
        params={"wn": 1.0, "zeta": 1.0},
    )

    plants["second_order_underdamped"] = PlantSpec(
        key="second_order_underdamped",
        name="G2: Second-order underdamped",
        description=(
            "Lightly damped second-order system (zeta = 0.2).  Open-loop step "
            "response overshoots markedly; a challenging case for overshoot "
            "suppression and an interesting robustness test due to resonant "
            "peaking."
        ),
        notes=(
            "G(s) = 1/(s^2 + 0.4s + 1), zeta = 0.2, wn = 1 rad/s. "
            "Represents a flexible mechanical structure / lightly damped actuator."
        ),
        factory=_g2_factory,
        params={"wn": 1.0, "zeta": 0.2},
    )

    plants["third_order"] = PlantSpec(
        key="third_order",
        name="G3: Third-order system",
        description=(
            "Three real poles at -1, -2, -4 with unit DC gain.  The extra "
            "dynamic lag introduces phase loss that stresses the derivative "
            "action and makes aggressive tuning destabilizing."
        ),
        notes=(
            "G(s) = 8/((s+1)(s+2)(s+4)) = 8/(s^3 + 7s^2 + 14s + 8). "
            "DC gain normalized to 1.  Represents a multi-stage process."
        ),
        factory=_g3_factory,
        params={"poles": (1.0, 2.0, 4.0)},
    )

    plants["fopdt"] = PlantSpec(
        key="fopdt",
        name="G4: First-order plus dead time (FOPDT)",
        description=(
            "First-order lag tau = 1 s with a 0.5 s pure transport delay. "
            "Dead time is the classic source of instability in process control; "
            "the PID must be detuned accordingly."
        ),
        notes=(
            "G(s) = e^{-0.5 s}/(s+1).  The delay is represented by a 2nd-order "
            "Pade approximation (numerator/denominator rational), which is exact "
            "for the phase/gain near DC but introduces a non-minimum-phase zero "
            "and becomes inaccurate at high frequency.  This limitation is "
            "documented; all FOPDT results should be read with it in mind."
        ),
        factory=_g4_factory,
        params={"tau": 1.0, "delay": 0.5, "pade_order": 2},
        delay_free_factory=lambda p: ct.tf([1.0], [p["tau"], 1.0]),
    )

    plants["dc_motor"] = PlantSpec(
        key="dc_motor",
        name="G5: DC motor speed control",
        description=(
            "Speed control of a field-controlled DC motor with armature "
            "inductance, resistance, rotor inertia and viscous friction.  A "
            "physically-grounded, realistic engineering benchmark."
        ),
        notes=(
            "G(s) = K/((J s + b)(L s + R) + K^2) with J=0.01 kg.m^2, "
            "b=0.1 N.m.s, K=0.01 N.m/A, R=1 Ohm, L=0.5 H.  These are typical "
            "textbook-scale parameters (cf. the well-known Control Tutorials for "
            "MATLAB/Simulink DC-motor example); values are an engineering "
            "assumption, not measured data.  DC gain ~ 0.0999."
        ),
        factory=_g5_factory,
        params={"J": 0.01, "b": 0.1, "K": 0.01, "R": 1.0, "L": 0.5},
        bounds_override={
            "kp": [0.0, 500.0],
            "ki": [0.0, 2000.0],
            "kd": [0.0, 50.0],
        },
    )

    return plants


#: Convenience: the single primary plant used for budget-sensitivity sweeps.
PRIMARY_PLANT = "second_order_critically_damped"