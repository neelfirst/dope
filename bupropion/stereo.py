"""Stereoisomer-resolved structure.

Eight species circulate after a racemic dose. The amine-bearing carbon of bupropion is
not touched by either reaction, so each enantiomer keeps its own configuration there and
the two metabolic branches are disjoint:

    R-bupropion -> (2R,3R)-hydroxybupropion, (1R,2R)-threo-, (1S,2R)-erythrohydrobupropion
    S-bupropion -> (2S,3S)-hydroxybupropion, (1S,2S)-threo-, (1R,2S)-erythrohydrobupropion

Hydroxylation closes a morpholinol ring and carbonyl reduction creates the C1 centre,
which is why reduction gives a threo/erythro pair from one enantiomer while
hydroxylation gives a single isomer.

Absorption is achiral: the dissolution kernel, ka, t_lag and f_abs are shared, and the
dose splits 50/50 in moles. Only disposition is stereoselective.

`split_racemic` turns a fitted racemic parameter set into this structure using the
measured exposure ratios. One knob, `formation_share`, says how much of each ratio is
attributed to stereoselective formation rather than stereoselective elimination. Every
setting reproduces the same single-dose plasma exposures; they differ in what they
predict at steady state and for free concentrations, which is the point of having it.
"""

from __future__ import annotations

import csv
import math
import pathlib
from dataclasses import dataclass, field, replace

from .params import Parameters, Provenance
from .species import LinearSystem, _build

MASTERS_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "masters2016"

PARENTAGE = {
    "ohb_RR": ("R", "f_ohb"), "ohb_SS": ("S", "f_ohb"),
    "thb_RR": ("R", "f_thb"), "thb_SS": ("S", "f_thb"),
    "ehb_SR": ("R", "f_ehb"), "ehb_RS": ("S", "f_ehb"),
}
PAIRS = {"ohb": ("ohb_RR", "ohb_SS"), "thb": ("thb_RR", "thb_SS"), "ehb": ("ehb_SR", "ehb_RS")}

# Masters et al. 2016, J Pharmacol Exp Ther 358:230, Table 1. Ratios of geometric mean
# AUC0-inf after a single 100 mg immediate-release racemic dose, n = 15.
MASTERS_AUC_RATIOS = {"parent": 1162 / 193, "ohb": 37421 / 580,
                      "thb": 5527 / 1433, "ehb": 1182 / 185}

# Masters 2016 Table 1, apparent terminal half-lives in h.
MASTERS_HALF_LIVES = {"ohb_RR": 19.3, "ohb_SS": 14.6, "thb_RR": 45.5,
                      "thb_SS": 8.2, "ehb_SR": 24.2, "ehb_RS": 14.6}

STEREO_PROVENANCE = {
    "auc_ratios": Provenance(
        "dimensionless", "measured",
        "Masters et al. 2016, JPET 358:230, Table 1; AUC0-inf ratios R/S = 6.02, "
        "RR/SS-hydroxy = 64.5, RR/SS-threo = 3.86, SR/RS-erythro = 6.39",
        "between-subject CV 49-84%; single dose, 100 mg IR, 15 subjects, one population"),
    "half_lives": Provenance(
        "h", "measured", "Masters 2016 Table 1 apparent terminal half-lives",
        "(1S,2S)-threohydrobupropion is reported at 8.2 h, shorter than the parent's 11.6 h, "
        "so its terminal slope is formation-limited and reading it as an elimination rate is "
        "wrong. It is the one isomer whose k_el here is not interpretable."),
    "V_c": Provenance(
        "L", "assumed", "the two enantiomers share the racemic central volume and the "
        "racemic k12/k21",
        "Masters reports Vd/F of 40.7 and 152 l/kg for R and S, but Vd/F moves with CL/F in "
        "non-compartmental analysis, so that spread is not evidence of a real volume difference"),
    "E_pre": Provenance(
        "fraction", "assumed", "shared by both enantiomers",
        "Masters infers presystemic carbonyl reduction from the R/S ratio at the first "
        "sampling times, which would make E_pre enantiomer-specific"),
    "k_inv": Provenance(
        "1/h", "assumed", "chiral inversion, zero by default",
        "Masters' sustained R/S ratio of about 6 argues against inversion in vivo; Bamfo 2023 "
        "(DMD 51:54) reports complete racemization in vitro. Set it non-zero and refit to test "
        "the hypothesis; nothing else in the model changes."),
}


@dataclass(frozen=True)
class EnantiomerParameters:
    V_c: float
    k10: float
    k12: float
    k21: float
    E_pre: float
    f_ohb: float
    f_thb: float
    f_ehb: float

    @property
    def f_sink(self) -> float:
        return 1.0 - self.f_ohb - self.f_thb - self.f_ehb

    @property
    def clearance(self) -> float:
        """Apparent CL/F in L/h: the central compartment receives (1 - E_pre) of the flux."""
        return self.k10 * self.V_c / (1.0 - self.E_pre)


@dataclass(frozen=True)
class StereoParameters:
    parent: dict
    V: dict
    k_el: dict
    k_inv: dict = field(default_factory=lambda: {"R": 0.0, "S": 0.0})
    ka: float = 12.0
    f_abs: float = 1.0
    t_lag: float = 0.22
    formation_share: float = 0.0

    def with_inversion(self, R_to_S: float, S_to_R: float) -> "StereoParameters":
        return replace(self, k_inv={"R": R_to_S, "S": S_to_R})


def split_racemic(p: Parameters, formation_share: float = 0.0,
                  auc_ratios: dict | None = None, half_lives: dict | None = None) -> StereoParameters:
    """Split a fitted racemic parameter set into the eight stereoisomers.

    An enantiomer takes half the molar dose, so AUC_e = 0.5 D / CL_e and the racemate's
    exposure is the sum: 1/CL_rac = (1/CL_R + 1/CL_S) / 2. With rho_p = AUC_R/AUC_S,

        CL_R = CL_rac (1 + 1/rho_p) / 2        CL_S = rho_p CL_R

    For a metabolite pair, three facts constrain four unknowns. Formation is conserved,
    (f_1 + f_2)/2 = f_m; the measured ratio is rho = (f_1/f_2)(CL_2/CL_1); and the racemic
    model's own exposure must come out, f_1/CL_1 + f_2/CL_2 = 2 f_m/CL_m. `formation_share`
    (a) closes it by setting f_1/f_2 = rho**a, which gives

        f_1  = 2 f_m rho**a / (1 + rho**a)          f_2  = 2 f_m / (1 + rho**a)
        CL_1 = CL_m (1 + 1/rho) rho**a / (1 + rho**a)   CL_2 = rho**(1-a) CL_1

    a = 0 puts the whole ratio in elimination and leaves formation achiral; a = 1 puts it
    all in formation and leaves the pair sharing one clearance. Every a reproduces the
    racemic exposures. Large a is bounded by the branch fractions summing to at most 1 per
    enantiomer; that bound is a result, so it raises rather than clamping.

    Metabolite elimination rates come from the measured isomer half-lives and the apparent
    volumes follow as V = CL/k_el, which is the racemic model's own convention.
    """
    if not 0.0 <= formation_share <= 1.0:
        raise ValueError(f"formation_share must be in [0, 1], got {formation_share!r}")
    rho = dict(MASTERS_AUC_RATIOS if auc_ratios is None else auc_ratios)
    t_half = dict(MASTERS_HALF_LIVES if half_lives is None else half_lives)

    cl_rac = p.k10 * p.V_c / (1.0 - p.E_pre)
    cl = {"R": 0.5 * cl_rac * (1.0 + 1.0 / rho["parent"])}
    cl["S"] = rho["parent"] * cl["R"]

    f_rac = {"ohb": p.f_ohb, "thb": p.f_thb, "ehb": p.f_ehb}
    cl_rac_met = {"ohb": p.V_ohb * p.k_el_ohb, "thb": p.V_thb * p.k_el_thb,
                  "ehb": p.V_ehb * p.k_el_ehb}

    f_iso, cl_iso = {}, {}
    for met, (from_R, from_S) in PAIRS.items():
        r, f_m, c_m = rho[met], f_rac[met], cl_rac_met[met]
        skew = r ** formation_share
        f_iso[from_R], f_iso[from_S] = 2 * f_m * skew / (1 + skew), 2 * f_m / (1 + skew)
        cl_iso[from_R] = c_m * (1 + 1 / r) * skew / (1 + skew)
        cl_iso[from_S] = r ** (1 - formation_share) * cl_iso[from_R]

    parent = {}
    for e in ("R", "S"):
        branch = {key: f_iso[iso] for iso, (src, key) in PARENTAGE.items() if src == e}
        total = sum(branch.values())
        if total > 1.0:
            raise ValueError(
                f"formation_share={formation_share} needs the {e}-enantiomer to send "
                f"{total:.3f} of its elimination to the measured metabolites: "
                f"{ {k: round(v, 3) for k, v in branch.items()} }. The exposure ratios cannot "
                f"come from formation to that degree at these racemic branch fractions. "
                f"Lower formation_share, or lower f_ohb (the Sager preset is 0.21).")
        k10 = cl[e] * (1.0 - p.E_pre) / p.V_c
        parent[e] = EnantiomerParameters(V_c=p.V_c, k10=k10, k12=p.k12, k21=p.k21,
                                         E_pre=p.E_pre, **branch)

    k_el = {iso: math.log(2) / t_half[iso] for iso in PARENTAGE}
    V = {iso: cl_iso[iso] / k_el[iso] for iso in PARENTAGE}
    return StereoParameters(parent=parent, V=V, k_el=k_el, ka=p.ka, f_abs=p.f_abs,
                            t_lag=p.t_lag, formation_share=formation_share)


def stereo_system(sp: StereoParameters) -> LinearSystem:
    """Eighteen states: two two-compartment enantiomers, six metabolites, ten sinks."""
    names = ["R_central", "R_peripheral", "S_central", "S_peripheral"]
    names += list(PARENTAGE)
    names += ["sink_R", "sink_S"] + [f"sink_{iso}" for iso in PARENTAGE]

    transfers, input_split, volumes, observable = [], {}, {}, {}
    for e in ("R", "S"):
        q = sp.parent[e]
        transfers += [(f"{e}_central", f"{e}_peripheral", q.k12),
                      (f"{e}_peripheral", f"{e}_central", q.k21),
                      (f"{e}_central", f"sink_{e}", q.k10 * q.f_sink)]
        input_split[f"{e}_central"] = 0.5 * (1.0 - q.E_pre)
        input_split[f"sink_{e}"] = 0.5 * q.E_pre * q.f_sink
        volumes[f"{e}_central"] = q.V_c
        observable[f"bup_{e}"] = f"{e}_central"

    other = {"R": "S", "S": "R"}
    for e, rate in sp.k_inv.items():
        if rate:
            transfers.append((f"{e}_central", f"{other[e]}_central", rate))

    for iso, (src, key) in PARENTAGE.items():
        q = sp.parent[src]
        f = getattr(q, key)
        transfers += [(f"{src}_central", iso, q.k10 * f), (iso, f"sink_{iso}", sp.k_el[iso])]
        input_split[iso] = 0.5 * q.E_pre * f
        volumes[iso] = sp.V[iso]
        observable[iso] = iso

    return _build(names, transfers, input_split, volumes, observable)


def load_digitized_profiles(path=None) -> dict:
    """Figure 1 of Masters 2016, 6 h onward, as {analyte: (times, concentrations)}.

    Produced by scripts/digitize_masters.py; see that file for the method and its limits.
    Points marked superimposed carry the value of the trace they overlap, so they are an
    upper bound on the dominant isomer rather than a reading of it.
    """
    rows = list(csv.DictReader((path or MASTERS_DIR / "figure1_profiles.csv").open()))
    out = {}
    for r in rows:
        out.setdefault(r["analyte"], []).append((float(r["time_h"]), float(r["conc_nM"])))
    return {a: tuple(map(list, zip(*sorted(v)))) for a, v in out.items()}
