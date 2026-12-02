"""Plant model and PID controller validation."""

import numpy as np
import control as ct
import pytest

from pid_optimization.plants import build_plants, PlantSpec
from pid_optimization.controller import (pid_transfer_function, ziegler_nichols_open_loop,
                                         manual_baseline_gains)
from pid_optimization.simulation import is_stable


def test_all_plants_unit_or_known_dc_gain_and_stable():
    plants = build_plants()
    expected = {
        "second_order_critically_damped": 1.0,
        "second_order_underdamped": 1.0,
        "third_order": 1.0,
        "fopdt": 1.0,          # Pade approx preserves DC gain
        "dc_motor": 0.01 / 0.1001,
    }
    for key, spec in plants.items():
        assert isinstance(spec, PlantSpec)
        assert is_stable(spec.tf), f"{key} open-loop should be stable"
        assert abs(ct.dcgain(spec.tf) - expected[key]) < 1e-6


def test_third_order_exact_coefficients():
    plants = build_plants()
    tf = plants["third_order"].tf
    np.testing.assert_allclose(np.asarray(tf.den[0][0]),
                               [1, 7, 14, 8], atol=1e-9)
    np.testing.assert_allclose(np.asarray(tf.num[0][0]), [8.0], atol=1e-9)


def test_pid_transfer_function_ideal():
    C = pid_transfer_function(2.0, 3.0, 1.0, form="ideal")
    # C = (1 s^2 + 2 s + 3)/s
    np.testing.assert_allclose(np.asarray(C.num[0][0]), [1, 2, 3], atol=1e-9)
    np.testing.assert_allclose(np.asarray(C.den[0][0]), [1, 0], atol=1e-9)


def test_pid_transfer_function_filtered_proper():
    kp, ki, kd, Tf = 2.0, 3.0, 1.0, 0.05
    C = pid_transfer_function(kp, ki, kd, form="filtered", derivative_filter=Tf)
    num = np.asarray(C.num[0][0]); den = np.asarray(C.den[0][0])
    assert len(num) <= len(den)  # proper
    np.testing.assert_allclose(num, [kp * Tf + kd, kp + ki * Tf, ki], atol=1e-9)


def test_zero_derivative_is_proper():
    C = pid_transfer_function(2.0, 3.0, 0.0, form="ideal")
    num = np.asarray(C.num[0][0])
    assert num[0] != 0  # leading zero trimmed


def test_zn_applicable_and_not():
    plants = build_plants()
    zn1 = ziegler_nichols_open_loop(plants["second_order_critically_damped"].tf_delay_free)
    assert zn1.applicable and zn1.kp > 0 and zn1.ki > 0 and zn1.kd > 0
    zn2 = ziegler_nichols_open_loop(plants["second_order_underdamped"].tf_delay_free)
    assert not zn2.applicable


def test_zn_fopdt_uses_exact_delay():
    plants = build_plants()
    spec = plants["fopdt"]
    zn = ziegler_nichols_open_loop(spec.tf_delay_free, delay=spec.time_delay)
    assert zn.applicable
    # identified dead time should be close to the true 0.5 s delay
    assert abs(zn.fitted["L"] - 0.5) < 0.1


def test_manual_baseline_positive():
    mg = manual_baseline_gains()
    assert mg["kp"] > 0 and mg["ki"] > 0 and mg["kd"] > 0
