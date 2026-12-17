"""Regression guard on the shipped calibration.

These assertions are falsifiable: they fail if a change to the engine, the parameters or the
data moves the held-out fit. They are not a claim about the model's correctness.
"""

import json
import math

import pytest

from bupropion import calibrate
from bupropion.data import TEST_STUDIES, TRAIN_STUDIES, load_studies

LABEL_STEADY_STATE_AUC_RATIO = {"ohb": 13.0, "thb": 7.0, "ehb": 1.4}


@pytest.fixture(scope="module")
def fitted():
    return calibrate.load(), load_studies()


def test_held_out_fit_is_within_published_tolerance(fitted):
    params, studies = fitted
    rep = calibrate.report(calibrate.evaluate([studies[s] for s in TEST_STUDIES], params))
    assert rep["gmfe_auc"] < 1.5
    assert rep["gmfe_cmax"] < 1.5
    assert rep["within_2fold_auc"] >= rep["n_profiles"] - 2


def test_training_fit_is_not_worse_than_held_out_by_much(fitted):
    params, studies = fitted
    train = calibrate.report(calibrate.evaluate([studies[s] for s in TRAIN_STUDIES], params))
    assert train["gmfe_auc"] < 1.4


def test_implied_steady_state_ratios_match_the_label(fitted):
    """AUC_m/AUC_p = f_m * CL_p / CL_m, never read off an AUC ratio in the other direction."""
    params, _ = fitted
    cl_parent = params.k10 * params.V_c / (1.0 - params.E_pre)
    for analyte, expected in LABEL_STEADY_STATE_AUC_RATIO.items():
        cl_m = getattr(params, f"k_el_{analyte}") * getattr(params, f"V_{analyte}")
        ratio = getattr(params, f"f_{analyte}") * cl_parent / cl_m
        assert 0.5 < ratio / expected < 2.0, f"{analyte}: implied {ratio:.2f} vs label {expected}"


def test_metabolite_half_lives_stay_fixed_at_their_documented_values(fitted):
    params, _ = fitted
    for analyte, hours in (("ohb", 20.0), ("thb", 37.0), ("ehb", 33.0)):
        assert math.log(2) / getattr(params, f"k_el_{analyte}") == pytest.approx(hours, rel=1e-6)


def test_fitted_file_declares_its_provenance(fitted):
    _, studies = fitted
    meta = json.loads(calibrate.FIT_PATH.read_text())["meta"]
    assert meta["branching"] in ("marok", "sager")
    expected = sum(len(studies[s].profiles) for s in TEST_STUDIES)
    assert meta["test"]["n_profiles"] == expected
