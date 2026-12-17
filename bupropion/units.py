"""Molar bookkeeping for bupropion and its metabolites.

Molecular weights are the free-base values used by the Open Systems Pharmacology
Bupropion-Model (PK-Sim 9.1 export, Marok et al. 2021, Pharmaceutics 13:331).

Labelled doses are bupropion hydrochloride. PK-Sim's protocols encode the free
base (150 mg label -> 130.2 mg), i.e. a factor of 239.741 / 276.198 = 0.8680.
"""

MW_BUPROPION = 239.741
MW_HYDROXYBUPROPION = 255.74
MW_THREOHYDROBUPROPION = 241.757
MW_ERYTHROHYDROBUPROPION = 241.757
MW_BUPROPION_HCL = 276.198

HCL_TO_BASE = MW_BUPROPION / MW_BUPROPION_HCL

MOLAR_MASS = {
    "bup": MW_BUPROPION,
    "ohb": MW_HYDROXYBUPROPION,
    "thb": MW_THREOHYDROBUPROPION,
    "ehb": MW_ERYTHROHYDROBUPROPION,
}

ANALYTE_LABEL = {
    "bup": "Bupropion",
    "ohb": "Hydroxybupropion",
    "thb": "Threohydrobupropion",
    "ehb": "Erythrohydrobupropion",
    "bup_R": "R-bupropion",
    "bup_S": "S-bupropion",
    "ohb_RR": "(2R,3R)-hydroxybupropion",
    "ohb_SS": "(2S,3S)-hydroxybupropion",
    "thb_RR": "(1R,2R)-threohydrobupropion",
    "thb_SS": "(1S,2S)-threohydrobupropion",
    "ehb_SR": "(1S,2R)-erythrohydrobupropion",
    "ehb_RS": "(1R,2S)-erythrohydrobupropion",
}


def label_mg_to_nmol(dose_mg: float) -> float:
    """Convert a labelled bupropion hydrochloride dose (mg) to nmol of base."""
    return dose_mg * HCL_TO_BASE / MW_BUPROPION * 1e6


def base_mg_to_nmol(dose_mg: float) -> float:
    """Convert a bupropion free-base dose (mg) to nmol."""
    return dose_mg / MW_BUPROPION * 1e6


def nmol_per_l_to_ng_per_ml(conc: float, analyte: str) -> float:
    return conc * MOLAR_MASS[analyte] / 1000.0


def ng_per_ml_to_nmol_per_l(conc: float, analyte: str) -> float:
    return conc * 1000.0 / MOLAR_MASS[analyte]
