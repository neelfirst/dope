import numpy as np
import pytest

from bupropion.pd import load_binding, load_potency, occupancy

STEADY_STATE = {"bup_R": 324.4, "bup_S": 53.2, "ohb_RR": 3654.7, "ohb_SS": 68.5,
                "thb_RR": 490.4, "thb_SS": 231.7, "ehb_SR": 110.9, "ehb_RS": 21.4}


def _conc(scale=1.0):
    return {k: np.array([v * scale]) for k, v in STEADY_STATE.items()}


def test_every_potency_and_binding_entry_declares_a_source():
    for entry in list(load_potency().values()) + list(load_binding().values()):
        assert entry.kind and entry.source


def test_unassayed_isomers_are_reported_rather_than_scored_as_zero():
    occ = occupancy(_conc(), "DAT")
    assert set(occ.omitted) == {"thb_RR", "thb_SS", "ehb_SR", "ehb_RS"}
    assert occ.inactive == ("ohb_RR",)
    assert set(occ.contributions) == {"bup_R", "bup_S", "ohb_SS"}


def test_occupancy_is_bounded_and_rises_with_concentration():
    thetas = [occupancy(_conc(s), "DAT").theta[0] for s in (0.1, 1.0, 10.0, 1e4)]
    assert all(0.0 < t < 1.0 for t in thetas)
    assert all(a < b for a, b in zip(thetas, thetas[1:]))
    assert thetas[-1] > 0.95


def test_occupancy_scales_with_the_unbound_brain_to_plasma_ratio():
    assert occupancy(_conc(), "DAT", kp_uu=2.0).theta[0] > occupancy(_conc(), "DAT").theta[0]
    assert occupancy(_conc(), "DAT", kp_uu={"bup_R": 0.0}).theta[0] < \
        occupancy(_conc(), "DAT").theta[0]


def test_scoring_racemic_hydroxybupropion_against_the_active_isomer_overstates_dat():
    """The reason the potency table is keyed by stereoisomer: (2R,3R) carries 98% of the
    circulating hydroxybupropion and does not inhibit DAT."""
    total = STEADY_STATE["ohb_RR"] + STEADY_STATE["ohb_SS"]
    shortcut = occupancy({"ohb_SS": np.array([total])}, "DAT").theta[0]
    correct = occupancy(_conc(), "DAT").theta[0]
    assert shortcut / correct > 4.0


def test_an_analyte_with_no_potency_at_the_target_is_an_error_not_a_silent_zero():
    with pytest.raises(ValueError):
        occupancy({"thb_RR": np.array([100.0])}, "DAT")
