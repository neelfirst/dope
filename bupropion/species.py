"""Compartment graph.

A `LinearSystem` is the whole pharmacokinetic structure: a state-transition
matrix over amounts (nmol) plus the split of the absorbed flux across states.
The engine knows nothing about bupropion; swapping `racemic_system` for another
builder is how a different model is tried. `stereo.stereo_system` is the second
builder: eighteen states over the eight circulating stereoisomers, built the same
way and run by the same engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import Parameters


@dataclass(frozen=True)
class LinearSystem:
    names: tuple[str, ...]
    A: np.ndarray
    input_split: np.ndarray
    volumes: dict
    observable: dict

    def index(self, name: str) -> int:
        return self.names.index(name)

    @property
    def n(self) -> int:
        return len(self.names)


def _build(names, transfers, input_split, volumes, observable) -> LinearSystem:
    idx = {n: i for i, n in enumerate(names)}
    A = np.zeros((len(names), len(names)))
    for src, dst, rate in transfers:
        A[idx[src], idx[src]] -= rate
        A[idx[dst], idx[src]] += rate
    split = np.zeros(len(names))
    for name, fraction in input_split.items():
        split[idx[name]] = fraction
    total = split.sum()
    if not np.isclose(total, 1.0):
        raise ValueError(f"input split sums to {total!r}, not 1")
    return LinearSystem(tuple(names), A, split, dict(volumes), dict(observable))


def racemic_system(p: Parameters) -> LinearSystem:
    """Two-compartment parent, one compartment per metabolite, four sinks.

    Parent disposition is biexponential because the digitized profiles are:
    the local half-life of bupropion rises from about 2 h at 1-4 h post-dose to
    about 21 h at 24-48 h (Kharasch 2019 IR 150 mg, Hsyu 1997, Hogeland 2007,
    Gao 2012). A single exponential cannot represent both ends.

    Metabolite formation is molar and 1:1, so no stoichiometric factor appears.
    """
    names = [
        "parent_central", "parent_peripheral",
        "ohb", "thb", "ehb",
        "sink_parent", "sink_ohb", "sink_thb", "sink_ehb",
    ]
    fractions = {"ohb": p.f_ohb, "thb": p.f_thb, "ehb": p.f_ehb, "sink_parent": p.f_sink}
    if min(fractions.values()) < 0.0:
        raise ValueError(f"branch fractions must be non-negative, got {fractions}")

    transfers = [
        ("parent_central", "parent_peripheral", p.k12),
        ("parent_peripheral", "parent_central", p.k21),
        ("ohb", "sink_ohb", p.k_el_ohb),
        ("thb", "sink_thb", p.k_el_thb),
        ("ehb", "sink_ehb", p.k_el_ehb),
    ]
    transfers += [("parent_central", dst, p.k10 * f) for dst, f in fractions.items()]

    input_split = {"parent_central": 1.0 - p.E_pre}
    for dst, f in fractions.items():
        input_split[dst] = input_split.get(dst, 0.0) + p.E_pre * f

    volumes = {"parent_central": p.V_c, "ohb": p.V_ohb, "thb": p.V_thb, "ehb": p.V_ehb}
    observable = {"bup": "parent_central", "ohb": "ohb", "thb": "thb", "ehb": "ehb"}
    return _build(names, transfers, input_split, volumes, observable)


def one_compartment_system(volume: float, k: float) -> LinearSystem:
    """Reference structure for the analytic tests."""
    return _build(["central", "sink"], [("central", "sink", k)],
                  {"central": 1.0}, {"central": volume}, {"drug": "central"})


def two_compartment_system(volume: float, k10: float, k12: float, k21: float) -> LinearSystem:
    return _build(
        ["central", "peripheral", "sink"],
        [("central", "peripheral", k12), ("peripheral", "central", k21), ("central", "sink", k10)],
        {"central": 1.0}, {"central": volume}, {"drug": "central"},
    )


BUILDERS = {"racemic": racemic_system}
