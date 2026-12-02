"""Simulation, stability and objective validation."""

import numpy as np
import control as ct
import pytest

from pid_optimization.plants import build_plants
from pid_optimization.controller import pid_transfer_function
from pid_optimization.simulation import (simulate_closed_loop, simulate_closed_loop_nonlinear,
                                          closed_loop_tf, is_stable, max_real_pole,
                                          open_loop_step_response)
from pid_optimization.objective import StepResponseObjective, default_objective_config


def test_closed_loop_stability_detection():
    plant = ct.tf([1], [1, 1])
    C_stable = pid_transfer_function(2, 1, 0, form="filtered", derivative_filter=0.05)
    cl = closed_loop_tf(plant, C_stable)
    assert is_stable(cl)
    # force instability with a negative-gain controller
    C_unstable = pid_transfer_function(-5, 0, 0, form="filtered", derivative_filter=0.05)
    cl2 = closed_loop_tf(plant, C_unstable)
    assert not is_stable(cl2)


def test_nonlinear_matches_linear_without_kd():
    p = build_plants()["second_order_critically_damped"]
    t = np.arange(0, 10, 0.01)
    kp, ki, kd = 4.0, 3.0, 0.0
    C = pid_transfer_function(kp, ki, kd, form="filtered", derivative_filter=0.05)
    lin = simulate_closed_loop(p.tf, C, t)
    nl = simulate_closed_loop_nonlinear(p.tf, kp, ki, kd, t, derivative_filter=0.05)
    # with zero derivative there is no kick; discretisation error must be small
    assert np.max(np.abs(lin.y - nl["y"])) < 0.02


def test_open_loop_step_delay():
    p = build_plants()["fopdt"]
    t = np.arange(0, 10, 0.01)
    y = open_loop_step_response(p.tf_delay_free, t, delay=0.5)
    assert abs(y[40]) < 1e-6          # still zero before delay
    assert abs(y[-1] - 1.0) < 1e-2    # reaches DC gain


def test_objective_penalises_unstable():
    p = build_plants()["second_order_critically_damped"]
    t = np.arange(0, 10, 0.01)
    obj = StepResponseObjective(p.tf, t, 1.0, "filtered", 0.05, default_objective_config())
    J_good = obj([5, 3, 1])
    J_bad = obj([0.0, 0.0, 0.0])  # no control -> huge error, high J
    assert np.isfinite(J_good) and J_good > 0
    assert J_bad > J_good


def test_objective_returns_metrics_dict():
    p = build_plants()["third_order"]
    t = np.arange(0, 10, 0.01)
    obj = StepResponseObjective(p.tf, t, 1.0, "filtered", 0.05, default_objective_config())
    J, met, info = obj.evaluate([8, 5, 2])
    assert "iae" in met and "settling_time" in met
    assert np.isfinite(J)


def test_max_real_pole():
    sys = ct.tf([1], [1, 2, 1])
    assert abs(max_real_pole(sys) - (-1.0)) < 1e-6
