"""Non-compartmental summaries of a simulated or observed profile."""

from __future__ import annotations

import numpy as np


def cmax_tmax(times, conc):
    times, conc = np.asarray(times, float), np.asarray(conc, float)
    i = int(np.argmax(conc))
    return float(conc[i]), float(times[i])


def auc(times, conc, t_start=None, t_end=None) -> float:
    times, conc = np.asarray(times, float), np.asarray(conc, float)
    lo = times[0] if t_start is None else t_start
    hi = times[-1] if t_end is None else t_end
    mask = (times >= lo) & (times <= hi)
    return float(np.trapezoid(conc[mask], times[mask]))


def terminal_slope(times, conc, n_points=4):
    """Log-linear regression over the last `n_points` positive observations."""
    times, conc = np.asarray(times, float), np.asarray(conc, float)
    ok = conc > 0
    t, c = times[ok][-n_points:], conc[ok][-n_points:]
    if len(t) < 2:
        return float("nan")
    slope = np.polyfit(t, np.log(c), 1)[0]
    return float(-slope)


def terminal_half_life(times, conc, n_points=4) -> float:
    k = terminal_slope(times, conc, n_points)
    return float(np.log(2) / k) if k > 0 else float("nan")


def summarize(times, conc, tau=None, t_start=None):
    c, t = cmax_tmax(times, conc)
    window = (t_start, None if tau is None else t_start + tau) if t_start is not None else (None, None)
    return {
        "cmax": c,
        "tmax": t,
        "cmin": float(np.min(conc)),
        "auc": auc(times, conc, *window),
        "terminal_half_life_h": terminal_half_life(times, conc),
    }


def accumulation_ratio(k: float, tau: float) -> float:
    """Analytic accumulation for a mono-exponential species at interval tau."""
    return 1.0 / (1.0 - np.exp(-k * tau))


def gmfe(predicted, observed) -> float:
    """Geometric mean fold error, as reported by Marok et al. 2021."""
    p, o = np.asarray(predicted, float), np.asarray(observed, float)
    ok = (p > 0) & (o > 0)
    return float(10 ** np.mean(np.abs(np.log10(p[ok] / o[ok]))))


def mrd(predicted, observed) -> float:
    """Mean relative deviation, as reported by Marok et al. 2021."""
    p, o = np.asarray(predicted, float), np.asarray(observed, float)
    ok = (p > 0) & (o > 0)
    return float(10 ** np.sqrt(np.mean((np.log10(p[ok]) - np.log10(o[ok])) ** 2)))


def fold_error(predicted, observed) -> np.ndarray:
    p, o = np.asarray(predicted, float), np.asarray(observed, float)
    return np.maximum(p / o, o / p)
