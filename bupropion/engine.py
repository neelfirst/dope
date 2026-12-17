"""Numerical core.

State vector: [absorbed_cumulative, *system_states], amounts in nmol, time in h.

The undissolved reservoir and the dissolved-but-unabsorbed gut amount are
algebraic, not integrated:

    dissolved(t) = sum_i D_i * F_i(t - t_i)
    gut(t)       = dissolved(t) - absorbed_cumulative(t)
    d(absorbed)/dt = ka * gut(t)

so the right-hand side never evaluates a Weibull density, which diverges at the
dose time when the shape parameter is below 1 (the IR formulation, shape 0.746).

Integration is segmented at dose times. Repeated dosing is handled by direct
integration; `simulate_superposed` is the independent check that the solver and
linear superposition agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from .absorption import Weibull
from .params import ALL_FORMULATIONS, Parameters
from .species import LinearSystem, racemic_system
from .units import label_mg_to_nmol


@dataclass(frozen=True)
class Dose:
    time_h: float
    amount_nmol: float
    formulation: str = "IR"


@dataclass(frozen=True)
class Result:
    times: np.ndarray
    amounts: np.ndarray
    system: LinearSystem
    doses: tuple
    t_lag: float = 0.0

    def amount(self, state: str) -> np.ndarray:
        return self.amounts[:, 1 + self.system.index(state)]

    def concentration(self, analyte: str) -> np.ndarray:
        state = self.system.observable[analyte]
        return self.amount(state) / self.system.volumes[state]

    @property
    def absorbed(self) -> np.ndarray:
        return self.amounts[:, 0]

    @property
    def dose_total(self) -> float:
        return sum(d.amount_nmol for d in self.doses)

    def dissolved(self, times=None) -> np.ndarray:
        t = self.times if times is None else np.asarray(times, dtype=float)
        return _dissolved(t - self.t_lag, self.doses)

    def mass_balance(self) -> np.ndarray:
        """Total molar amount accounted for at each output time."""
        dissolved = self.dissolved()
        undissolved = self.dose_total - dissolved
        gut = dissolved - self.absorbed
        return undissolved + gut + self.amounts[:, 1:].sum(axis=1)


def schedule_from_regimen(dose_mg, interval_h, n_doses, formulation="XL", start_h=0.0):
    """Build a dosing schedule from a labelled (hydrochloride) dose in mg."""
    amount = label_mg_to_nmol(dose_mg)
    return [Dose(start_h + i * interval_h, amount, formulation) for i in range(n_doses)]


def _kernels(doses):
    out = []
    for d in doses:
        kernel = ALL_FORMULATIONS.get(d.formulation)
        if kernel is None:
            raise KeyError(f"unknown formulation {d.formulation!r}; have {sorted(ALL_FORMULATIONS)}")
        out.append(kernel)
    return out


def _dissolved(t, doses, kernels=None):
    kernels = kernels or _kernels(doses)
    t = np.atleast_1d(np.asarray(t, dtype=float))
    total = np.zeros_like(t)
    for d, k in zip(doses, kernels):
        total += d.amount_nmol * k.fraction(t - d.time_h)
    return total


def simulate(times, doses=(), params: Parameters | None = None, system: LinearSystem | None = None,
             initial=None, ka=None, f_abs=None, t_lag=None, rtol=1e-9, atol=1e-10) -> Result:
    params = params or Parameters()
    system = system if system is not None else racemic_system(params)
    ka = params.ka if ka is None else ka
    f_abs = params.f_abs if f_abs is None else f_abs
    t_lag = params.t_lag if t_lag is None else t_lag

    doses = tuple(sorted(doses, key=lambda d: d.time_h))
    doses = tuple(Dose(d.time_h, d.amount_nmol * f_abs, d.formulation) for d in doses)
    kernels = _kernels(doses)

    times = np.asarray(times, dtype=float)
    if np.any(np.diff(times) < 0):
        raise ValueError("output times must be non-decreasing")

    A, split = system.A, system.input_split

    def rhs(t, y):
        gut = max(float(_dissolved(t - t_lag, doses, kernels)[0]) - y[0], 0.0)
        flux = ka * gut
        dy = np.empty_like(y)
        dy[0] = flux
        dy[1:] = A @ y[1:] + flux * split
        return dy

    y0 = np.zeros(system.n + 1)
    if initial is not None:
        y0[1:] = initial

    t0 = min([times[0]] + [d.time_h for d in doses])
    breakpoints = sorted({t0, *[d.time_h for d in doses], *[d.time_h + t_lag for d in doses],
                          float(times[-1])})
    breakpoints = [b for b in breakpoints if t0 <= b <= times[-1]] or [t0, float(times[-1])]
    if breakpoints[-1] < times[-1]:
        breakpoints.append(float(times[-1]))

    out = np.empty((len(times), system.n + 1))
    filled = np.zeros(len(times), dtype=bool)
    on_start = np.isclose(times, t0)
    out[on_start] = y0
    filled |= on_start

    y = y0
    for a, b in zip(breakpoints[:-1], breakpoints[1:]):
        if b <= a:
            continue
        want = (times > a) & (times <= b) & ~filled
        sol = solve_ivp(rhs, (a, b), y, method="LSODA", rtol=rtol, atol=atol,
                        dense_output=True, t_eval=times[want] if want.any() else None)
        if not sol.success:
            raise RuntimeError(f"integration failed on [{a}, {b}]: {sol.message}")
        if want.any():
            out[want] = sol.y.T
            filled |= want
        y = sol.sol(b)
    if not filled.all():
        out[~filled] = y

    return Result(times, out, system, doses, t_lag)


def simulate_superposed(times, doses=(), params: Parameters | None = None,
                        system: LinearSystem | None = None, **kw) -> Result:
    """Sum of single-dose responses. Exact for this linear, time-invariant model."""
    params = params or Parameters()
    system = system if system is not None else racemic_system(params)
    times = np.asarray(times, dtype=float)
    total = np.zeros((len(times), system.n + 1))
    for d in doses:
        shifted = times - d.time_h
        grid = np.concatenate(([0.0], shifted[shifted > 0]))
        single = simulate(grid, [Dose(0.0, d.amount_nmol, d.formulation)], params, system, **kw)
        block = np.zeros((len(times), system.n + 1))
        block[shifted > 0] = single.amounts[1:]
        total += block
    return Result(times, total, system, tuple(doses), params.t_lag)
