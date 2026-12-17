"""Agreement with closed-form solutions."""

import numpy as np
import pytest

from bupropion.absorption import ErlangTransit, Weibull
from bupropion.engine import Dose, simulate
from bupropion.species import one_compartment_system, two_compartment_system

TIMES = np.linspace(0.0, 48.0, 193)


def test_one_compartment_bolus_matches_exponential():
    k, v, a0 = 0.17, 42.0, 1000.0
    system = one_compartment_system(v, k)
    r = simulate(TIMES, [], system=system, initial=[a0, 0.0])
    assert np.allclose(r.concentration("drug"), a0 / v * np.exp(-k * TIMES), rtol=1e-7, atol=1e-9)


def test_two_compartment_bolus_matches_biexponential():
    k10, k12, k21, v, a0 = 0.25, 0.0838, 0.0458, 300.0, 1e6
    system = two_compartment_system(v, k10, k12, k21)
    r = simulate(TIMES, [], system=system, initial=[a0, 0.0, 0.0])

    b = k10 + k12 + k21
    alpha = 0.5 * (b + np.sqrt(b * b - 4 * k21 * k10))
    beta = 0.5 * (b - np.sqrt(b * b - 4 * k21 * k10))
    expected = a0 / v * (((alpha - k21) / (alpha - beta)) * np.exp(-alpha * TIMES)
                         + ((k21 - beta) / (alpha - beta)) * np.exp(-beta * TIMES))
    assert np.allclose(r.concentration("drug"), expected, rtol=1e-6, atol=1e-9)


def test_first_order_absorption_matches_bateman():
    k, ka, v, dose = 0.12, 1.4, 55.0, 2.5e5
    system = one_compartment_system(v, k)
    r = simulate(TIMES, [Dose(0.0, dose, "SOLUTION")], system=system, ka=ka, f_abs=1.0, t_lag=0.0)
    expected = dose * ka / (v * (ka - k)) * (np.exp(-k * TIMES) - np.exp(-ka * TIMES))
    assert np.allclose(r.concentration("drug"), expected, rtol=1e-6, atol=1e-9)


def test_bateman_with_lagged_dose_start():
    k, ka, v, dose, t0 = 0.12, 1.4, 55.0, 2.5e5, 6.0
    system = one_compartment_system(v, k)
    r = simulate(TIMES, [Dose(t0, dose, "SOLUTION")], system=system, ka=ka, f_abs=1.0, t_lag=0.0)
    dt = np.clip(TIMES - t0, 0.0, None)
    expected = np.where(TIMES >= t0,
                        dose * ka / (v * (ka - k)) * (np.exp(-k * dt) - np.exp(-ka * dt)), 0.0)
    assert np.allclose(r.concentration("drug"), expected, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("shape", [0.6, 0.746, 1.0, 1.88, 4.4])
def test_weibull_half_dissolved_at_t50(shape):
    k = Weibull(t50_h=2.0, shape=shape)
    assert k.fraction(2.0) == pytest.approx(0.5, abs=1e-12)
    assert k.fraction(0.0) == pytest.approx(0.0, abs=1e-12)
    assert k.fraction(1e6) == pytest.approx(1.0, abs=1e-12)


def test_release_kernels_integrate_to_unity():
    t = np.linspace(0.0, 400.0, 400001)
    for kernel in (Weibull(t50_h=3.83, shape=1.88), ErlangTransit(n=4, ktr_h=1.1)):
        density = np.gradient(kernel.fraction(t), t)
        assert np.trapezoid(density, t) == pytest.approx(1.0, abs=1e-4)
