"""Metric validation against analytically known systems."""

import numpy as np
import pytest
import control as ct

from pid_optimization.metrics import compute_metrics
from pid_optimization.simulation import SimulationResult


def _sim_from_step(sys, t, ref=1.0):
    r = np.full_like(t, ref)
    y = np.asarray(ct.step_response(sys, T=t).outputs).squeeze() * ref
    u = np.zeros_like(t)
    return SimulationResult(t=t, y=y, u=u, r=r, stable=True, max_real_pole=-1.0, finite=True)


def test_underdamped_overshoot_matches_analytic():
    # G = 1/(s^2+0.4s+1), zeta=0.2 -> %OS = exp(-zeta pi / sqrt(1-zeta^2))*100
    zeta = 0.2
    t = np.linspace(0, 40, 8000)
    sys = ct.tf([1.0], [1.0, 0.4, 1.0])
    sim = _sim_from_step(sys, t)
    m = compute_metrics(sim)
    analytic = np.exp(-zeta * np.pi / np.sqrt(1 - zeta ** 2)) * 100
    assert abs(m.overshoot_pct - analytic) < 1.0


def test_first_order_rise_time_and_ess():
    # G = 1/(s+1): 10-90% rise time = ln(9) ~= 2.197 s, zero overshoot, zero ess
    t = np.linspace(0, 20, 4000)
    sys = ct.tf([1.0], [1.0, 1.0])
    sim = _sim_from_step(sys, t)
    m = compute_metrics(sim)
    assert abs(m.rise_time - np.log(9)) < 0.05
    assert m.overshoot_pct < 1e-6
    assert abs(m.steady_state_error) < 1e-3


def test_first_order_iae_analytic():
    # IAE for G=1/(s+1) step over [0,T] equals 1 - e^{-T}
    T = 10.0
    t = np.linspace(0, T, 5000)
    sys = ct.tf([1.0], [1.0, 1.0])
    sim = _sim_from_step(sys, t)
    m = compute_metrics(sim)
    assert abs(m.iae - (1 - np.exp(-T))) < 1e-2


def test_unstable_has_no_settling():
    # unstable closed-loop poles -> no meaningful settling time
    t = np.linspace(0, 5, 500)
    sim = SimulationResult(t=t, y=np.exp(t), u=np.zeros_like(t), r=np.ones_like(t),
                           stable=False, max_real_pole=1.0, finite=True)
    m = compute_metrics(sim)
    assert m.settled is False
    assert m.settling_time is None
