"""Superposition, dose proportionality and accumulation."""

import numpy as np
import pytest

from bupropion import Dose, preset, schedule_from_regimen, simulate, simulate_superposed
from bupropion.nca import accumulation_ratio, auc, cmax_tmax
from bupropion.species import one_compartment_system

ANALYTES = ("bup", "ohb", "thb", "ehb")
PARAMS = preset("marok")


def test_repeated_dosing_equals_sum_of_single_doses():
    times = np.linspace(0.0, 96.0, 385)
    doses = schedule_from_regimen(150, 12, 4, "SR")
    direct = simulate(times, doses, PARAMS)
    superposed = simulate_superposed(times, doses, PARAMS)
    for analyte in ANALYTES:
        assert np.allclose(direct.concentration(analyte), superposed.concentration(analyte),
                           rtol=1e-5, atol=1e-7)


def test_mixed_formulation_schedule_superposes():
    times = np.linspace(0.0, 72.0, 289)
    doses = [Dose(0.0, 3e5, "IR"), Dose(8.0, 3e5, "SR"), Dose(24.0, 6e5, "XL")]
    direct = simulate(times, doses, PARAMS)
    superposed = simulate_superposed(times, doses, PARAMS)
    for analyte in ANALYTES:
        assert np.allclose(direct.concentration(analyte), superposed.concentration(analyte),
                           rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("factor", [0.5, 2.0, 3.0])
def test_dose_proportionality(factor):
    times = np.linspace(0.0, 120.0, 601)
    base = simulate(times, schedule_from_regimen(150, 24, 1, "XL"), PARAMS)
    scaled = simulate(times, schedule_from_regimen(150 * factor, 24, 1, "XL"), PARAMS)
    for analyte in ANALYTES:
        b, s = base.concentration(analyte), scaled.concentration(analyte)
        assert np.allclose(s, factor * b, rtol=1e-6, atol=1e-9)
        assert cmax_tmax(times, s)[1] == pytest.approx(cmax_tmax(times, b)[1])


def test_steady_state_auc_over_tau_equals_single_dose_auc_to_infinity():
    """Exact identity for linear kinetics; the strongest check on accumulation."""
    tau, n = 24.0, 40
    single_t = np.linspace(0.0, 4000.0, 40001)
    single = simulate(single_t, schedule_from_regimen(300, tau, 1, "XL"), PARAMS)

    multi_t = np.linspace(0.0, (n - 1) * tau + tau, 20001)
    multi = simulate(multi_t, schedule_from_regimen(300, tau, n, "XL"), PARAMS)
    start = (n - 1) * tau

    for analyte in ANALYTES:
        auc_inf = auc(single_t, single.concentration(analyte))
        auc_tau = auc(multi_t, multi.concentration(analyte), start, start + tau)
        assert auc_tau == pytest.approx(auc_inf, rel=2e-3)


def test_accumulation_ratio_matches_closed_form_for_one_compartment():
    k, ka, v, tau, n = 0.12, 1.4, 55.0, 12.0, 60
    system = one_compartment_system(v, k)
    times = np.linspace(0.0, n * tau, 24001)
    doses = [Dose(i * tau, 1e5, "SOLUTION") for i in range(n)]
    r = simulate(times, doses, system=system, ka=ka, f_abs=1.0, t_lag=0.0)

    trough = float(np.interp((n - 1) * tau, times, r.concentration("drug")))
    first_trough = float(np.interp(tau, times, r.concentration("drug")))
    expected = accumulation_ratio(k, tau)
    assert trough / first_trough == pytest.approx(expected, rel=1e-3)


def test_accumulation_grows_with_metabolite_half_life():
    """Threohydrobupropion (longest half-life) must accumulate most."""
    tau, n = 24.0, 30
    times = np.linspace(0.0, n * tau, 7201)
    r = simulate(times, schedule_from_regimen(300, tau, n, "XL"), PARAMS)
    start = (n - 1) * tau
    ratios = {}
    for analyte in ANALYTES:
        c = r.concentration(analyte)
        ratios[analyte] = auc(times, c, start, start + tau) / auc(times, c, 0.0, tau)
    assert ratios["thb"] > ratios["ehb"] > ratios["ohb"] > ratios["bup"]
