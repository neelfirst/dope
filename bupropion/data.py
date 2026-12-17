"""Observed data from the Open Systems Pharmacology Bupropion-Model.

Source: https://github.com/Open-Systems-Pharmacology/Bupropion-Model
(`Bupropion-Model.json`, PK-Sim 9.1 export, GPLv2), the model published as
Marok et al. 2021, Pharmaceutics 13:331. The export carries the clinical
concentration-time data digitized from the original publications, together with
the dosing protocol, formulation and population of each simulation.

`scripts/extract_osp.py` regenerates the two CSV files from that export.
Concentrations are converted to nmol/L using the molecular weight recorded with
each dataset. Doses in `studies.csv` are bupropion free base, as PK-Sim stores
them.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .engine import Dose
from .params import OSP_FORMULATION_ALIASES
from .units import base_mg_to_nmol

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "osp"

TRAIN_STUDIES = [
    "Connarn 2017 - 75 mg IR (n=30)",
    "Connarn 2017 - 100 mg IR (n=32)",
    "Connarn, 2017 - 100 mg SR (n=30)",
    "Connarn, 2017 - 150 mg SR (n=32)",
    "Connarn 2017 - 150 mg ER (n=30)",
    "Connarn 2017 - 300 mg ER (n=30)",
    "Kharasch 2019 - 150 mg IR 1l1 (n=21)",
]

TEST_STUDIES = [
    "Patent 1a - 100 mg IR MD (n=30)",
    "Patent 1b - 150 mg SR MD (n=49)",
    "Patent 1a - 300 mg ER MD (n=30)",
    "Patent 3 - 300 mg ER MD (n=38)",
    "Benowitz 2013 - 150 mg SR MD (n=42)",
    "Posner 1985 - 100 mg IR (n=8)",
    "Hesse 2006 - Male 75 mg IR (n=7)",
    "Hsyu 1997 - 150 mg SR (n=34)",
    "Hogeland 2007 - 100 mg SR (n=12)",
    "Findlay 1981 - 100 mg IR (n=12) male",
    "Findlay 1981 - 200 mg IR (n=12) male",
    "Kustra 1999 - 300 mg SR (n=24)",
    "Paiment 2012 - 450 mg ER (n=10)",
]


@dataclass(frozen=True)
class Study:
    study_id: str
    formulation: str
    osp_formulation: str
    individual: str
    protocol: str
    dose_mg_base: float
    schedule: tuple
    profiles: dict

    @property
    def n_doses(self) -> int:
        return len(self.schedule)

    @property
    def is_multiple_dose(self) -> bool:
        return self.n_doses > 1

    def doses(self, formulation: str | None = None) -> list:
        form = formulation or self.formulation
        return [Dose(t, base_mg_to_nmol(mg), form) for t, mg in self.schedule]

    def observation_window(self) -> tuple:
        ts = [t for prof in self.profiles.values() for t in prof[0]]
        return (min(ts), max(ts))

    def last_dose_before(self, t: float) -> float:
        prior = [d for d, _ in self.schedule if d <= t + 1e-9]
        return max(prior) if prior else float("nan")


def _parse_schedule(text: str) -> tuple:
    out = []
    for item in text.split(";"):
        if not item:
            continue
        t, mg = item.split("@")
        out.append((float(t), float(mg)))
    return tuple(out)


def load_studies(data_dir: Path | None = None) -> dict:
    data_dir = data_dir or DATA_DIR
    obs = {}
    with open(data_dir / "observations.csv", newline="") as f:
        for r in csv.DictReader(f):
            obs.setdefault(r["study_id"], {}).setdefault(r["analyte"], []).append(
                (float(r["time_h"]), float(r["conc_nmol_per_l"])))

    studies = {}
    with open(data_dir / "studies.csv", newline="") as f:
        for r in csv.DictReader(f):
            sid = r["study_id"]
            profiles = {}
            for analyte, points in obs.get(sid, {}).items():
                points.sort()
                t = np.array([p[0] for p in points])
                c = np.array([p[1] for p in points])
                profiles[analyte] = (t, c)
            studies[sid] = Study(
                study_id=sid,
                formulation=OSP_FORMULATION_ALIASES.get(r["formulation"], r["formulation"]),
                osp_formulation=r["formulation"],
                individual=r["individual"],
                protocol=r["protocol"],
                dose_mg_base=float(r["dose_mg_base"]) if r["dose_mg_base"] else float("nan"),
                schedule=_parse_schedule(r["schedule_h"]),
                profiles=profiles,
            )
    return studies
