"""Pharmacodynamic proxy: transporter occupancy from free plasma concentrations.

This is post-processing on the concentration arrays a simulation already produced. It
adds no state and does not enter the differential equations, so it cannot change the
pharmacokinetics.

For one transporter, each analyte occupies a fraction C_u/(C_u + IC50) of the sites, and
the unoccupied fraction is the product over analytes:

    theta = 1 - prod_i (1 - C_u,i / (C_u,i + IC50_i)),    C_u,i = fu_i * Kp_uu,i * C_i

which is competitive inhibition of a single site by several ligands at once. It assumes
plasma free concentration drives brain exposure (Kp_uu = 1 by default, with no human
data to set it otherwise), that IC50 from a uptake assay stands for in vivo occupancy,
and that nothing else competes.

Analytes with no published potency are not treated as inactive. They are returned in
`omitted`, so a reported occupancy always carries the list of what it left out. Six of
the eight stereoisomers have never been assayed.

Pairing a racemic metabolite concentration with a single-isomer IC50 is the trap this
module exists to avoid: 98% of circulating hydroxybupropion is the (2R,3R) isomer, which
does not inhibit DAT, so scoring total hydroxybupropion against the (2S,3S) potency
overstates DAT occupancy by about 4.6-fold. The table is keyed by stereoisomer, so a
racemic analyte name simply finds no potency and is reported as omitted.
"""

from __future__ import annotations

import csv
import pathlib
from dataclasses import dataclass

import numpy as np

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
POTENCY_PATH = DATA_DIR / "transporter_potency.csv"
BINDING_PATH = DATA_DIR / "free_fraction.csv"


@dataclass(frozen=True)
class Potency:
    analyte: str
    target: str
    ic50_nM: float | None
    kind: str
    source: str
    note: str


@dataclass(frozen=True)
class Binding:
    analyte: str
    fu: float
    kind: str
    source: str
    note: str


@dataclass(frozen=True)
class Occupancy:
    target: str
    theta: np.ndarray
    contributions: dict
    omitted: tuple
    inactive: tuple

    def summary(self) -> str:
        parts = [f"{self.target}: peak {self.theta.max():.1%}"]
        if self.inactive:
            parts.append("measured inactive: " + ", ".join(self.inactive))
        if self.omitted:
            parts.append("never assayed: " + ", ".join(self.omitted))
        return "  |  ".join(parts)


def load_potency(path=POTENCY_PATH) -> dict:
    out = {}
    for row in csv.DictReader(path.open()):
        value = row["ic50_nM"].strip()
        out[(row["analyte"], row["target"])] = Potency(
            row["analyte"], row["target"], float(value) if value else None,
            row["kind"], row["source"], row["note"])
    return out


def load_binding(path=BINDING_PATH) -> dict:
    return {row["analyte"]: Binding(row["analyte"], float(row["fu"]), row["kind"],
                                    row["source"], row["note"])
            for row in csv.DictReader(path.open())}


def free_concentration(analyte: str, conc, binding: dict, kp_uu=1.0):
    if analyte not in binding:
        raise KeyError(f"no free fraction for {analyte!r}; have {sorted(binding)}")
    k = kp_uu.get(analyte, 1.0) if isinstance(kp_uu, dict) else kp_uu
    return np.asarray(conc, dtype=float) * binding[analyte].fu * k


def occupancy(concentrations: dict, target: str, kp_uu=1.0,
              potency: dict | None = None, binding: dict | None = None) -> Occupancy:
    """Fractional occupancy of `target` by every analyte in `concentrations` with a potency.

    `concentrations` maps analyte name to an array in nM. `kp_uu` is the unbound
    brain-to-plasma ratio, a scalar or a per-analyte mapping; it is 1 because no human
    Kp,uu has been measured for bupropion or any metabolite, not because 1 is likely.
    """
    potency = load_potency() if potency is None else potency
    binding = load_binding() if binding is None else binding

    unoccupied, contributions, omitted, inactive = None, {}, [], []
    for analyte, conc in concentrations.items():
        entry = potency.get((analyte, target))
        if entry is None:
            omitted.append(analyte)
            continue
        if entry.ic50_nM is None:
            (inactive if "inactive" in entry.kind else omitted).append(analyte)
            continue
        free = free_concentration(analyte, conc, binding, kp_uu)
        share = free / (free + entry.ic50_nM)
        contributions[analyte] = share
        unoccupied = (1.0 - share) if unoccupied is None else unoccupied * (1.0 - share)

    if unoccupied is None:
        raise ValueError(f"no analyte in {sorted(concentrations)} has a potency at {target!r}")
    return Occupancy(target, 1.0 - unoccupied, contributions, tuple(omitted), tuple(inactive))
