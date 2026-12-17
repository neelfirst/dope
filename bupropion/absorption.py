"""Formulation release kernels.

A kernel returns the cumulative *fraction dissolved* at time t after a dose.
The engine never differentiates it: the undissolved reservoir is recovered
algebraically as `dose * F(t) - absorbed`, which keeps the integrable
singularity of a Weibull with shape < 1 out of the right-hand side.

Weibull parameters are those of the OSP Bupropion-Model formulations
(Marok et al. 2021, Supplementary Table S2.2). IR and SR were fitted to plasma
profiles; ER/XL was derived from an in vitro dissolution profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammainc


@dataclass(frozen=True)
class Instant:
    """Dissolution complete at the moment of dosing. Used for analytic tests."""

    def fraction(self, t):
        return np.where(np.asarray(t, dtype=float) >= 0.0, 1.0, 0.0)


@dataclass(frozen=True)
class Weibull:
    t50_h: float
    shape: float
    lag_h: float = 0.0

    @property
    def scale_h(self) -> float:
        return self.t50_h / math.log(2.0) ** (1.0 / self.shape)

    def fraction(self, t):
        u = (np.asarray(t, dtype=float) - self.lag_h) / self.scale_h
        u = np.clip(u, 0.0, None)
        return -np.expm1(-(u**self.shape))


@dataclass(frozen=True)
class FirstOrder:
    k_h: float
    lag_h: float = 0.0

    def fraction(self, t):
        u = np.clip(np.asarray(t, dtype=float) - self.lag_h, 0.0, None)
        return -np.expm1(-self.k_h * u)


@dataclass(frozen=True)
class ErlangTransit:
    n: int
    ktr_h: float
    lag_h: float = 0.0

    def fraction(self, t):
        u = np.clip(np.asarray(t, dtype=float) - self.lag_h, 0.0, None)
        return gammainc(self.n, self.ktr_h * u)


KERNELS = {"weibull": Weibull, "first_order": FirstOrder, "erlang": ErlangTransit}
