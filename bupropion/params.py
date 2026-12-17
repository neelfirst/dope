"""Model parameters with provenance.

Every value carries a classification:

    measured  reported experimental observation
    fitted    estimated here, or by a cited model, against clinical plasma data
    assumed   set by judgement; not estimable from the available data

All volumes are apparent (V/F). Bupropion has never been administered
intravenously to humans, so F is unknown and only V/F, CL/F and f_m/CL_m are
identifiable from plasma. See `OPEN_ASSUMPTIONS`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace

from .absorption import Instant, Weibull


@dataclass(frozen=True)
class Provenance:
    unit: str
    kind: str
    source: str
    uncertainty: str = ""


@dataclass(frozen=True)
class Parameters:
    ka: float = 2.0

    V_c: float = 300.0
    k10: float = 0.25
    k12: float = 0.0838
    k21: float = 0.0458
    E_pre: float = 0.30

    f_ohb: float = 0.580
    f_thb: float = 0.2145
    f_ehb: float = 0.0655

    V_ohb: float = 400.0
    V_thb: float = 520.0
    V_ehb: float = 730.0
    k_el_ohb: float = math.log(2) / 20.0
    k_el_thb: float = math.log(2) / 37.0
    k_el_ehb: float = math.log(2) / 33.0


    f_abs: float = 1.0
    t_lag: float = 0.25

    @property
    def f_sink(self) -> float:
        return 1.0 - self.f_ohb - self.f_thb - self.f_ehb

    def with_values(self, **kw) -> "Parameters":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)


PROVENANCE = {
    "ka": Provenance(
        "1/h", "fitted", "this model, fitted to Connarn 2017 + Kharasch 2019 parent profiles; bounded to "
        "0.2-12 /h",
        "shared across formulations by assumption, so all formulation dependence sits in the Weibull "
        "dissolution kernel; partly redundant with t_lag"),
    "V_c": Provenance(
        "L", "fitted", "this model; apparent V1/F. Fitted as V_c / (1 - E_pre), which is what the parent "
        "profile identifies: the central compartment receives (1 - E_pre) * flux, so pinning E_pre at "
        "0, 0.25, 0.5, 0.75 and 0.9 and refitting recovers V_c / (1 - E_pre) = 800-840 L every time "
        "(scripts/epre_scan.py)",
        "V_c alone is not identifiable; fitting it directly drives it to zero as E_pre approaches 1"),
    "k10": Provenance("1/h", "fitted", "this model; total elimination rate from the central parent compartment"),
    "k12": Provenance("1/h", "fitted", "this model; central -> peripheral"),
    "k21": Provenance("1/h", "fitted", "this model; peripheral -> central"),
    "E_pre": Provenance(
        "fraction", "fitted", "this model; first-pass extraction of the absorbed flux. It does change the "
        "held-out fit, so it is not pure degeneracy: pinned at 0 the test-set GMFE is 1.70 with 21/37 "
        "profiles within 2-fold, against 1.19 and 36/37 when fitted (scripts/epre_scan.py)",
        "no published estimate exists; bounded to 0.95 because at 1 the central compartment carries no "
        "mass and stops being the source of the metabolites"),
    "f_ohb": Provenance(
        "molar fraction of parent elimination", "assumed",
        "Marok et al. 2021 Figure S2.1.1, CYP2B6 = 58% after a single 150 mg dose",
        "Sager 2016 in vitro gives 0.21; Turpeinen 2005 clinical gives 0.26-0.40"),
    "f_thb": Provenance(
        "molar fraction of parent elimination", "assumed",
        "Marok 2021 11beta-HSD1 = 28%, split 0.766/0.234 by the two kcat values at shared Km 39.1 uM "
        "(8.185 vs 2.506 1/min, OSP Bupropion-Model.json)",
        "Sager 2016 in vitro gives 0.68"),
    "f_ehb": Provenance(
        "molar fraction of parent elimination", "assumed",
        "Marok 2021 11beta-HSD1 = 28%, kcat split (see f_thb)",
        "Sager 2016 in vitro gives 0.06"),
    "V_ohb": Provenance("L", "fitted", "this model; apparent V/F of hydroxybupropion"),
    "V_thb": Provenance("L", "fitted", "this model; apparent V/F of threohydrobupropion"),
    "V_ehb": Provenance("L", "fitted", "this model; apparent V/F of erythrohydrobupropion"),
    "k_el_ohb": Provenance(
        "1/h", "measured", "Wellbutrin XL label 12.3, t1/2 = 20 h; NOT fitted. Only one training study "
        "(Kharasch 2019) is sampled beyond 24 h for hydroxybupropion, and fitting against it drives the "
        "rate into a region where the implied steady-state AUC ratio to parent is 27 against an observed "
        "11.8-15.7",
        "label SD +/- 5 h; the digitized long profiles imply 22-30 h, so this value is at the fast end "
        "of the observed range. It is nearly equal to the parent beta-phase half-life, so formation and "
        "elimination are weakly separated."),
    "k_el_thb": Provenance(
        "1/h", "measured", "Wellbutrin XL label 12.3, t1/2 = 37 h; NOT fitted, because the training set "
        "(single dose, 24 h for threohydrobupropion) carries no information on a 37 h terminal phase",
        "label SD +/- 13 h"),
    "k_el_ehb": Provenance(
        "1/h", "measured", "Wellbutrin XL label 12.3, t1/2 = 33 h; NOT fitted, for the same reason as k_el_thb",
        "label SD +/- 10 h"),
    "t_lag": Provenance(
        "h", "fitted", "this model; onset delay shared by all formulations",
        "stands in for gastric emptying and dissolution onset, which a whole-body PBPK model "
        "represents explicitly and a reduced-order model does not; without it the first sample "
        "of every IR and SR profile is over-predicted up to 10-fold"),
    "f_abs": Provenance(
        "fraction", "assumed", "complete absorption, following Marok et al. 2021",
        "radiolabel recovery was 87% urine + 10% faeces after 200 mg (Wellbutrin XL label, 12.3 Elimination); "
        "Sager 2016 suggests absorption may be incomplete"),
}

FORMULATIONS = {
    "IR": Weibull(t50_h=3.1188348794 / 60.0, shape=0.7460593061),
    "SR": Weibull(t50_h=100.0 / 60.0, shape=1.0029181203),
    "XL": Weibull(t50_h=230.0 / 60.0, shape=1.88),
}

FORMULATION_PROVENANCE = {
    "IR": Provenance("t50 min, shape", "fitted",
                     "OSP Bupropion-Model.json 'IR Formulation (Weibull)'; fitted to plasma profiles"),
    "SR": Provenance("t50 min, shape", "fitted",
                     "OSP Bupropion-Model.json 'SR Formulation (Weibull)'; fitted to plasma profiles"),
    "XL": Provenance("t50 min, shape", "measured",
                     "OSP Bupropion-Model.json 'ER Formulation (Weibull)'; from an in vitro dissolution "
                     "profile via Langenbucher"),
}

OSP_FORMULATION_ALIASES = {
    "IR Formulation (Weibull)": "IR",
    "SR Formulation (Weibull)": "SR",
    "SR Formulation 2 (used for east asian studies)": "SR2",
    "ER Formulation (Weibull)": "XL",
    "Capsule_Cocktail": "CAP",
}

EXTRA_FORMULATIONS = {
    "SOLUTION": Instant(),
    "SR2": Weibull(t50_h=54.1345664925 / 60.0, shape=0.6),
    "CAP": Weibull(t50_h=10.6360885426 / 60.0, shape=4.4252031231),
}

ALL_FORMULATIONS = {**FORMULATIONS, **EXTRA_FORMULATIONS}

BRANCHING_PRESETS = {
    "marok": {"f_ohb": 0.580, "f_thb": 0.2145, "f_ehb": 0.0655},
    "sager": {"f_ohb": 0.21, "f_thb": 0.68, "f_ehb": 0.06},
}

BRANCHING_PRESET_SOURCES = {
    "marok": "Marok et al. 2021, Pharmaceutics 13:331, Figure S2.1.1 (PBPK fit to human plasma): "
             "CYP2B6 58%, 11beta-HSD1 28%, CYP2C19 13%, renal ~1%",
    "sager": "Sager et al. 2016, Drug Metab Dispos 44:1709, Table 2 (human liver S9, in vitro): "
             "OH 0.21-0.23, threo 0.66-0.68, erythro 0.06, 4'-OH 0.04-0.05",
}

OPEN_ASSUMPTIONS = {
    "branching": "The molar formation fractions are irreconcilable between sources: Marok 2021 fits "
                 "f_ohb = 0.58 to human plasma, Sager 2016 measures 0.21 in liver S9, and Turpeinen 2005 "
                 "infers 0.26-0.40 clinically. The default is Marok because the validation data are plasma. "
                 "Switch with --branching sager. This is the dominant structural uncertainty of the model.",
    "bioavailability": "F is unknown. Bupropion has no human intravenous reference dose. Only V/F, CL/F and "
                       "f_m/CL_m are identifiable from plasma, so the formation fractions are fixed from an "
                       "external source and the metabolite clearances are fitted. Reading f_m off a plasma "
                       "AUC ratio would conflate it with CL_m, since AUC_m/AUC_p = f_m * CL_p / CL_m.",
    "first_pass": "E_pre is not quantified by any source. Connarn 2015 found no intestinal CYP2B6 but "
                  "intestinal threohydrobupropion formation at 25% of the liver rate; Masters 2016 infers "
                  "presystemic carbonyl reduction from the R/S ratio. Extracted drug is branched by the same "
                  "fractions as systemic metabolism. E_pre is correlated with V_c and its fitted value should "
                  "be read as a shape parameter, not as a measured extraction ratio.",
    "metabolite_ratio_spread": "Observed steady-state molar AUC ratios to parent span a factor of three "
                               "between studies: OSP Patent/Benowitz 11.8-15.7, Wellbutrin XL label ~13, "
                               "Kharasch 2019 (patients) 23.3, Posner 1985 38.8 for hydroxybupropion. "
                               "No single parameter set reproduces all of them.",
    "ohb_identifiability": "The hydroxybupropion half-life (label 20 h) is close to the parent beta-phase "
                           "half-life (label 21 h), so its formation and elimination are weakly separated. "
                           "Threo- (37 h) and erythrohydrobupropion (33 h) are clearly elimination-limited.",
    "not_modelled": "4'-OH-bupropion, the m-chlorobenzoic acid glycine conjugate (the actual major urinary "
                    "metabolite), glucuronides, enterohepatic recirculation, CYP2D6 inhibition by the "
                    "metabolites and plasma protein binding are all absorbed into the elimination sinks.",
    "linearity": "No autoinduction or time-dependent clearance was found in any source. The Wellbutrin XL "
                 "label asserts linear kinetics over 300-450 mg/day, and the digitized data are dose "
                 "proportional (IR 75->100 mg: AUC x1.31 for dose x1.33; ER 150->300 mg: x2.00 for x2).",
    "stereochemistry": "A single racemic parent is modelled. Masters 2016 reports an R/S AUC ratio of 6.0 "
                       "for parent and 64.5 for hydroxybupropion, so the racemate is an average over two "
                       "very different kinetic species.",
}


def preset(name: str = "marok", **overrides) -> Parameters:
    if name not in BRANCHING_PRESETS:
        raise KeyError(f"unknown branching preset {name!r}; have {sorted(BRANCHING_PRESETS)}")
    return Parameters(**{**BRANCHING_PRESETS[name], **overrides})


def provenance_table(params: Parameters) -> list[tuple]:
    rows = []
    for f in fields(params):
        p = PROVENANCE.get(f.name)
        value = getattr(params, f.name)
        rows.append((f.name, value, p.unit if p else "", p.kind if p else "unclassified",
                     p.source if p else "", p.uncertainty if p else ""))
    return rows
