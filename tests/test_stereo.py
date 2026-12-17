import csv
import math
import pathlib

import numpy as np
import pytest

from bupropion import calibrate
from bupropion.engine import Dose, simulate
from bupropion.params import BRANCHING_PRESETS, preset
from bupropion.species import racemic_system
from bupropion.stereo import (MASTERS_AUC_RATIOS, PAIRS, PARENTAGE, split_racemic,
                              stereo_system)

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "masters2016"
DOSE = [Dose(0.0, 1e6, "IR")]
TIMES = np.concatenate([np.linspace(0.0, 48.0, 4000), np.linspace(48.5, 3000.0, 4000)])


def _run(system, params):
    return simulate(TIMES, DOSE, params, system)


def _auc(result, analyte):
    return float(np.trapezoid(result.concentration(analyte), result.times))


def test_stereo_reduces_to_the_racemic_model_when_the_isomers_are_identical():
    p = preset("marok")
    flat = {k: 1.0 for k in MASTERS_AUC_RATIOS}
    half = {"ohb_RR": math.log(2) / p.k_el_ohb, "ohb_SS": math.log(2) / p.k_el_ohb,
            "thb_RR": math.log(2) / p.k_el_thb, "thb_SS": math.log(2) / p.k_el_thb,
            "ehb_SR": math.log(2) / p.k_el_ehb, "ehb_RS": math.log(2) / p.k_el_ehb}
    sp = split_racemic(p, 0.0, auc_ratios=flat, half_lives=half)
    rac, ste = _run(racemic_system(p), p), _run(stereo_system(sp), p)
    for analyte, isomers in {"bup": ("bup_R", "bup_S"), **PAIRS}.items():
        total = sum(ste.concentration(i) for i in isomers)
        assert np.allclose(total, rac.concentration(analyte), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("share", [0.0, 0.05, 0.1])
def test_the_split_preserves_every_racemic_exposure(share):
    p = calibrate.load()
    rac, ste = _run(racemic_system(p), p), _run(stereo_system(split_racemic(p, share)), p)
    for analyte, isomers in {"bup": ("bup_R", "bup_S"), **PAIRS}.items():
        assert sum(_auc(ste, i) for i in isomers) == pytest.approx(_auc(rac, analyte), rel=1e-3)


def test_the_split_reproduces_the_measured_isomer_ratios():
    ste = _run(stereo_system(split_racemic(calibrate.load(), 0.0)), calibrate.load())
    observed = {"parent": _auc(ste, "bup_R") / _auc(ste, "bup_S")}
    observed.update({m: _auc(ste, hi) / _auc(ste, lo) for m, (hi, lo) in PAIRS.items()})
    for key, ratio in MASTERS_AUC_RATIOS.items():
        assert observed[key] == pytest.approx(ratio, rel=1e-3)


def test_formation_cannot_explain_the_isomer_ratios_at_either_branching_preset():
    """A result, not a guard: at both published branch-fraction sets the R enantiomer would
    have to send more than all of its elimination to the measured metabolites."""
    for name in BRANCHING_PRESETS:
        p = calibrate.load().with_values(**BRANCHING_PRESETS[name])
        hi = 0.0
        for a in np.arange(0.0, 1.0001, 0.005):
            try:
                split_racemic(p, float(a))
            except ValueError:
                break
            hi = float(a)
        assert hi < 0.15, f"{name}: formation_share up to {hi} is feasible"


def test_chiral_inversion_moves_the_enantiomer_ratio_toward_unity():
    p = calibrate.load()
    sp = split_racemic(p, 0.0)
    ratios = []
    for rate in (0.0, 0.02, 0.1, 0.5):
        r = _run(stereo_system(sp.with_inversion(rate, rate)), p)
        ratios.append(_auc(r, "bup_R") / _auc(r, "bup_S"))
    assert ratios[0] == pytest.approx(MASTERS_AUC_RATIOS["parent"], rel=1e-3)
    assert all(a > b for a, b in zip(ratios, ratios[1:]))
    assert ratios[-1] < 2.0


def test_stereo_mass_balance_over_repeated_doses():
    p = calibrate.load()
    doses = [Dose(24.0 * i, 1e6, "XL") for i in range(5)]
    times = np.linspace(0.0, 400.0, 3000)
    r = simulate(times, doses, p, stereo_system(split_racemic(p, 0.0)))
    assert np.abs(r.mass_balance() - r.dose_total).max() / r.dose_total < 1e-9


def test_digitized_figure_matches_the_published_non_compartmental_analysis():
    rows = list(csv.DictReader((DATA / "figure1_profiles.csv").open()))
    assert len(rows) == 96 and len({r["analyte"] for r in rows}) == 12

    series = {}
    for r in rows:
        series.setdefault(r["analyte"], []).append((float(r["time_h"]), float(r["conc_nM"])))
    table = {(r["analyte"], r["isomer"]): r
             for r in csv.DictReader((DATA / "table1_nca.csv").open())}

    # Elimination-rate-limited metabolites: the tail of the digitized mean curve must
    # recover the authors' own terminal half-life.
    for analyte, key in [("ohb_RR", ("hydroxybupropion", "RR")),
                         ("thb_RR", ("threohydrobupropion", "RR")),
                         ("ehb_SR", ("erythrohydrobupropion", "SR"))]:
        t, c = np.array(sorted(series[analyte])).T
        tail = t >= 24
        fitted = -math.log(2) / np.polyfit(t[tail], np.log(c[tail]), 1)[0]
        assert fitted == pytest.approx(float(table[key]["t_half_h"]), rel=0.2)

    at24 = {a: dict(v)[24.0] for a, v in series.items()}
    for metabolite, (hi, lo) in PAIRS.items():
        assert at24[hi] / at24[lo] == pytest.approx(MASTERS_AUC_RATIOS[metabolite], rel=1.0)


def test_parentage_covers_every_isomer_once():
    assert sorted(PARENTAGE) == sorted(i for pair in PAIRS.values() for i in pair)
    assert {src for src, _ in PARENTAGE.values()} == {"R", "S"}
