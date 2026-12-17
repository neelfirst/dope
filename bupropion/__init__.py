"""Reduced-order pharmacokinetic model of oral bupropion and its three active metabolites.

Research model for exploring kinetics. Not a dosing tool. Simulated
concentrations do not support any inference about therapeutic equivalence,
clinical efficacy or dosing safety.
"""

from .engine import Dose, Result, schedule_from_regimen, simulate, simulate_superposed
from .params import FORMULATIONS, Parameters, preset
from .species import racemic_system

__all__ = ["Dose", "Result", "Parameters", "FORMULATIONS", "preset", "racemic_system",
           "simulate", "simulate_superposed", "schedule_from_regimen"]
