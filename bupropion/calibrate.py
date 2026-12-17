"""Staged least-squares calibration against the OSP digitized data.

Staged because the parameters are strongly correlated:

    1. fixed       f_abs, the molar branch fractions, the Weibull kernels
    2. parent      ka, V_c, k10, k12, k21, E_pre   (bupropion profiles only)
    3. metabolites V_m, k_el_m                     (parent frozen)
    4. held out    the steady-state studies, predicted without refitting

Residuals are in log space: the four analytes span three decades, and relative
error is what the model is judged on. Each study is weighted by sqrt(n).

The branch fractions are never fitted. They are fixed from an external source
because f_m and CL_m are not separately identifiable from plasma:
AUC_m/AUC_p = f_m * CL_p / CL_m.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .data import TEST_STUDIES, TRAIN_STUDIES, load_studies
from .engine import simulate
from .nca import auc, cmax_tmax, gmfe, mrd
from .params import Parameters, preset
from .species import racemic_system

PARENT_KEYS = ("ka", "t_lag", "V_c_app", "k10", "k12", "k21", "E_pre")
E_PRE_MAX = 0.95
METABOLITE_KEYS = {"ohb": ("V_ohb",), "thb": ("V_thb",), "ehb": ("V_ehb",)}
TERMINAL_MIN_H = 24.0
JOINT_KEYS = PARENT_KEYS + ("V_ohb", "V_thb", "V_ehb")


def _logit(v):
    return math.log(v / (1.0 - v))
FIT_PATH = Path(__file__).resolve().parent.parent / "data" / "fitted_parameters.json"


def _n_subjects(study_id: str) -> float:
    m = re.search(r"\(n=(\d+)\)", study_id)
    return float(m.group(1)) if m else 1.0


def _encode(params: Parameters, keys) -> np.ndarray:
    """V_c_app = V_c / (1 - E_pre) is the identifiable combination.

    The parent concentration depends on E_pre and V_c only through that ratio: the input to
    the central compartment is (1 - E_pre) * flux, so a pinned-E_pre scan recovers the same
    V_c / (1 - E_pre) at every value. Fitting V_c directly sends it to zero as E_pre
    approaches 1. E_pre is bounded away from 1 because at E_pre = 1 the central compartment
    carries no mass and stops being the source of the metabolites.
    """
    out = []
    for k in keys:
        if k == "E_pre":
            out.append(_logit(getattr(params, k)))
        elif k == "V_c_app":
            out.append(math.log(params.V_c / (1.0 - params.E_pre)))
        else:
            out.append(math.log(getattr(params, k)))
    return np.array(out)


def _bounds(keys):
    lo = np.full(len(keys), -np.inf)
    hi = np.full(len(keys), np.inf)
    for i, k in enumerate(keys):
        if k == "E_pre":
            lo[i], hi[i] = _logit(1e-4), _logit(E_PRE_MAX)
        elif k == "t_lag":
            lo[i], hi[i] = math.log(1e-3), math.log(1.5)
        elif k == "ka":
            lo[i], hi[i] = math.log(0.2), math.log(12.0)
    return lo, hi


def _decode(x, params: Parameters, keys) -> Parameters:
    values, v_c_app = {}, None
    for k, xi in zip(keys, x):
        if k == "E_pre":
            values[k] = 1.0 / (1.0 + math.exp(-xi))
        elif k == "V_c_app":
            v_c_app = math.exp(xi)
        else:
            values[k] = math.exp(xi)
    out = params.with_values(**values)
    if v_c_app is not None:
        out = out.with_values(V_c=v_c_app * (1.0 - out.E_pre))
    return out


def predict(study, params: Parameters, analytes=None, pad_h=0.0) -> dict:
    analytes = analytes or tuple(study.profiles)
    system = racemic_system(params)
    times = sorted({0.0, *(t for a in analytes for t in study.profiles[a][0])})
    if pad_h:
        times = sorted({*times, times[-1] + pad_h})
    times = np.array(times)
    r = simulate(times, study.doses(), params, system)
    return {a: np.interp(study.profiles[a][0], times, r.concentration(a)) for a in analytes}


def _residuals(params: Parameters, studies, analytes, t_min=None) -> np.ndarray:
    """Log-space residuals, each profile weighted sqrt(n_subjects / n_points).

    Normalising by the number of points stops the six 24 h Connarn arms from swamping the
    single 72 h profile, which is the only training data on any metabolite terminal phase.
    """
    chunks = []
    for s in studies:
        present = [a for a in analytes if a in s.profiles]
        if not present:
            continue
        pred = predict(s, params, tuple(present))
        for a in present:
            t, obs = s.profiles[a]
            keep = slice(None) if t_min is None else (t - s.last_dose_before(t[-1]) >= t_min)
            if t_min is not None and not np.any(keep):
                continue
            p = np.clip(pred[a][keep], 1e-12, None)
            o = obs[keep]
            w = math.sqrt(_n_subjects(s.study_id) / len(o))
            chunks.append(w * (np.log(p) - np.log(o)))
    return np.concatenate(chunks) if chunks else np.zeros(1)


def fit(studies=None, branching="marok", start: Parameters | None = None, verbose=True) -> Parameters:
    all_studies = studies or load_studies()
    train = [all_studies[s] for s in TRAIN_STUDIES]
    params = start or preset(branching)

    def stage(keys, analytes, subset=None, t_min=None):
        nonlocal params
        target = subset or train
        x0 = _encode(params, keys)
        lo, hi = _bounds(keys)
        x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)
        sol = least_squares(
            lambda x: _residuals(_decode(x, params, keys), target, analytes, t_min),
            x0, bounds=(lo, hi), method="trf", xtol=1e-10, ftol=1e-10, max_nfev=400)
        params = _decode(sol.x, params, keys)
        if verbose:
            rms = math.sqrt(np.mean(sol.fun**2))
            shown = {k: (params.V_c / (1 - params.E_pre) if k == "V_c_app" else getattr(params, k))
                     for k in keys}
            print(f"  {'+'.join(analytes):18s} nfev={sol.nfev:3d} rms={rms:.4f} "
                  + " ".join(f"{k}={v:.4g}" for k, v in shown.items()))
        return params

    if verbose:
        print(f"stage 2: parent disposition (branching preset = {branching})")
    stage(PARENT_KEYS, ("bup",))

    if verbose:
        print("stage 3: metabolite volumes, parent frozen; elimination rates fixed from the label")
    for analyte, keys in METABOLITE_KEYS.items():
        stage(keys, (analyte,))

    if verbose:
        print("stage 4: joint refinement; the three metabolite elimination rates stay fixed")
    stage(JOINT_KEYS, ("bup", "ohb", "thb", "ehb"))
    return params


@dataclass(frozen=True)
class StudyMetrics:
    study_id: str
    analyte: str
    cmax_pred: float
    cmax_obs: float
    tmax_pred: float
    tmax_obs: float
    auc_pred: float
    auc_obs: float

    @property
    def cmax_fold(self) -> float:
        return max(self.cmax_pred / self.cmax_obs, self.cmax_obs / self.cmax_pred)

    @property
    def auc_fold(self) -> float:
        return max(self.auc_pred / self.auc_obs, self.auc_obs / self.auc_pred)


def evaluate(studies, params: Parameters) -> list:
    rows = []
    for s in studies:
        pred = predict(s, params)
        for a, (t, obs) in s.profiles.items():
            cp, tp = cmax_tmax(t, pred[a])
            co, to = cmax_tmax(t, obs)
            rows.append(StudyMetrics(s.study_id, a, cp, co, tp, to,
                                     auc(t, pred[a]), auc(t, obs)))
    return rows


def report(rows, label="") -> dict:
    out = {"label": label, "n_profiles": len(rows)}
    by_analyte = {}
    for a in ("bup", "ohb", "thb", "ehb"):
        sel = [r for r in rows if r.analyte == a]
        if not sel:
            continue
        by_analyte[a] = {
            "n": len(sel),
            "gmfe_auc": gmfe([r.auc_pred for r in sel], [r.auc_obs for r in sel]),
            "gmfe_cmax": gmfe([r.cmax_pred for r in sel], [r.cmax_obs for r in sel]),
            "mrd_cmax": mrd([r.cmax_pred for r in sel], [r.cmax_obs for r in sel]),
            "tmax_abs_err_h": float(np.mean([abs(r.tmax_pred - r.tmax_obs) for r in sel])),
            "within_2fold_auc": sum(r.auc_fold <= 2 for r in sel),
            "within_2fold_cmax": sum(r.cmax_fold <= 2 for r in sel),
        }
    out["by_analyte"] = by_analyte
    out["gmfe_auc"] = gmfe([r.auc_pred for r in rows], [r.auc_obs for r in rows])
    out["gmfe_cmax"] = gmfe([r.cmax_pred for r in rows], [r.cmax_obs for r in rows])
    out["within_2fold_auc"] = sum(r.auc_fold <= 2 for r in rows)
    out["within_2fold_cmax"] = sum(r.cmax_fold <= 2 for r in rows)
    return out


def save(params: Parameters, path: Path | None = None, meta=None) -> Path:
    path = path or FIT_PATH
    path.write_text(json.dumps({"parameters": params.as_dict(), "meta": meta or {}}, indent=2))
    return path


def load(path: Path | None = None) -> Parameters:
    path = path or FIT_PATH
    if not path.exists():
        return preset("marok")
    return Parameters(**json.loads(path.read_text())["parameters"])


def main(branching="marok"):
    studies = load_studies()
    params = fit(studies, branching=branching)
    train_rows = evaluate([studies[s] for s in TRAIN_STUDIES], params)
    test_rows = evaluate([studies[s] for s in TEST_STUDIES], params)
    train_report, test_report = report(train_rows, "train"), report(test_rows, "test")
    save(params, meta={"branching": branching, "train": train_report, "test": test_report})
    return params, train_report, test_report


if __name__ == "__main__":
    import sys
    p, tr, te = main(sys.argv[1] if len(sys.argv) > 1 else "marok")
    print(json.dumps({"train": tr, "test": te}, indent=2))
