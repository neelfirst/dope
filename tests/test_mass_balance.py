"""Molar conservation, terminal emptying and branch accounting."""

import numpy as np
import pytest

from bupropion import Dose, preset, schedule_from_regimen, simulate
from bupropion.data import load_studies
from bupropion.units import base_mg_to_nmol, label_mg_to_nmol, ng_per_ml_to_nmol_per_l, nmol_per_l_to_ng_per_ml

PARAMS = preset("marok")


@pytest.mark.parametrize("formulation", ["IR", "SR", "XL", "SOLUTION"])
def test_mass_is_conserved_single_dose(formulation):
    times = np.linspace(0.0, 240.0, 2401)
    r = simulate(times, schedule_from_regimen(300, 24, 1, formulation), PARAMS)
    err = np.abs(r.mass_balance() - r.dose_total) / r.dose_total
    assert err.max() < 1e-9


def test_mass_is_conserved_repeated_dosing():
    times = np.linspace(0.0, 480.0, 4801)
    r = simulate(times, schedule_from_regimen(150, 12, 20, "SR"), PARAMS)
    err = np.abs(r.mass_balance() - r.dose_total) / r.dose_total
    assert err.max() < 1e-9


def test_everything_ends_in_the_sinks():
    times = np.array([0.0, 4000.0])
    r = simulate(times, schedule_from_regimen(300, 24, 3, "XL"), PARAMS)
    sinks = sum(r.amount(s) for s in ("sink_parent", "sink_ohb", "sink_thb", "sink_ehb"))
    assert sinks[-1] == pytest.approx(r.dose_total, rel=1e-6)
    for state in ("parent_central", "parent_peripheral", "ohb", "thb", "ehb"):
        assert r.amount(state)[-1] / r.dose_total < 1e-6


def test_branch_fractions_set_terminal_sink_split():
    """Every molecule reaching a metabolite must end in that metabolite's sink."""
    times = np.array([0.0, 6000.0])
    r = simulate(times, schedule_from_regimen(300, 24, 1, "IR"), PARAMS)
    total = r.dose_total
    for analyte, fraction in (("ohb", PARAMS.f_ohb), ("thb", PARAMS.f_thb), ("ehb", PARAMS.f_ehb)):
        assert r.amount(f"sink_{analyte}")[-1] / total == pytest.approx(fraction, rel=1e-5)
    assert r.amount("sink_parent")[-1] / total == pytest.approx(PARAMS.f_sink, rel=1e-5)


def test_incomplete_absorption_scales_everything():
    times = np.linspace(0.0, 240.0, 1201)
    doses = schedule_from_regimen(300, 24, 1, "XL")
    full = simulate(times, doses, PARAMS)
    half = simulate(times, doses, PARAMS.with_values(f_abs=0.5))
    assert np.allclose(half.concentration("bup"), 0.5 * full.concentration("bup"), rtol=1e-6)
    assert half.mass_balance().max() == pytest.approx(0.5 * full.dose_total, rel=1e-9)


def test_presystemic_extraction_conserves_mass_and_shifts_metabolite_peak():
    times = np.linspace(0.0, 120.0, 1201)
    doses = schedule_from_regimen(150, 24, 1, "IR")
    none = simulate(times, doses, PARAMS.with_values(E_pre=0.0))
    heavy = simulate(times, doses, PARAMS.with_values(E_pre=0.8))
    for r in (none, heavy):
        assert np.abs(r.mass_balance() - r.dose_total).max() / r.dose_total < 1e-9
    assert heavy.concentration("bup").max() < none.concentration("bup").max()
    assert times[np.argmax(heavy.concentration("ohb"))] < times[np.argmax(none.concentration("ohb"))]


def test_dose_unit_conversions_round_trip():
    assert label_mg_to_nmol(150.0) == pytest.approx(base_mg_to_nmol(130.2), rel=2e-4)
    for analyte in ("bup", "ohb", "thb", "ehb"):
        assert ng_per_ml_to_nmol_per_l(nmol_per_l_to_ng_per_ml(123.4, analyte), analyte) == pytest.approx(123.4)


def test_osp_dataset_loads_and_is_internally_consistent():
    studies = load_studies()
    assert len(studies) == 46
    total_points = sum(len(t) for s in studies.values() for t, _ in s.profiles.values())
    assert total_points == 1545
    for s in studies.values():
        assert s.schedule, f"{s.study_id} has no dosing schedule"
        assert all(c > 0 for _, conc in s.profiles.values() for c in conc)
