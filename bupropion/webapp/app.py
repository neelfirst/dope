"""Flask front end. Holds no pharmacokinetics: it calls the same engine as the CLI."""

from __future__ import annotations

import numpy as np
from flask import Flask, jsonify, render_template, request

from .. import calibrate
from ..data import TEST_STUDIES, TRAIN_STUDIES, load_studies
from ..engine import Dose, simulate
from ..nca import summarize
from ..params import (ALL_FORMULATIONS, BRANCHING_PRESET_SOURCES, BRANCHING_PRESETS,
                      OPEN_ASSUMPTIONS, PROVENANCE, Parameters, preset)
from ..pd import occupancy
from ..species import racemic_system
from ..stereo import PARENTAGE, split_racemic, stereo_system
from ..units import ANALYTE_LABEL, label_mg_to_nmol

ANALYTES = ("bup", "ohb", "thb", "ehb")
STEREO_ANALYTES = ("bup_R", "bup_S") + tuple(PARENTAGE)
TARGETS = ("DAT", "NET")
MAX_DOSES = 200
MAX_POINTS = 4000


def _params_from(payload) -> Parameters:
    base = calibrate.load() if payload.get("fitted", True) else preset(payload.get("branching", "marok"))
    if payload.get("branching") in BRANCHING_PRESETS:
        base = base.with_values(**BRANCHING_PRESETS[payload["branching"]])
    overrides = {k: float(v) for k, v in (payload.get("params") or {}).items()
                 if k in Parameters.__dataclass_fields__ and v not in ("", None)}
    return base.with_values(**overrides)


def _doses_from(payload) -> list:
    out = []
    for d in (payload.get("doses") or [])[:MAX_DOSES]:
        form = str(d.get("formulation", "XL")).upper()
        if form not in ALL_FORMULATIONS:
            raise ValueError(f"unknown formulation {form!r}")
        out.append(Dose(float(d["time_h"]), label_mg_to_nmol(float(d["mg"])), form))
    if not out:
        raise ValueError("at least one dose is required")
    return sorted(out, key=lambda d: d.time_h)


def create_app() -> Flask:
    app = Flask(__name__)
    studies = load_studies()

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            formulations=sorted(ALL_FORMULATIONS),
            branchings=sorted(BRANCHING_PRESETS),
            branching_sources=BRANCHING_PRESET_SOURCES,
            analytes=[(a, ANALYTE_LABEL[a]) for a in ANALYTES],
            stereo_analytes=[(a, ANALYTE_LABEL[a]) for a in STEREO_ANALYTES],
            targets=TARGETS,
            names={a: ANALYTE_LABEL[a] for a in ANALYTES + STEREO_ANALYTES},
            editable=[(k, getattr(preset("marok"), k), PROVENANCE[k].kind, PROVENANCE[k].unit,
                       PROVENANCE[k].source, PROVENANCE[k].uncertainty)
                      for k in Parameters.__dataclass_fields__ if k in PROVENANCE],
            assumptions=OPEN_ASSUMPTIONS,
            studies=sorted(
                (sid, s.formulation, s.n_doses, "train" if sid in TRAIN_STUDIES
                 else ("test" if sid in TEST_STUDIES else ""))
                for sid, s in studies.items()),
        )

    @app.post("/api/simulate")
    def api_simulate():
        body = request.get_json(force=True)
        out = []
        for payload in body.get("scenarios", [])[:8]:
            params = _params_from(payload)
            doses = _doses_from(payload)
            end = float(payload.get("until_h") or doses[-1].time_h + 72.0)
            n = min(int(payload.get("points", 1500)), MAX_POINTS)
            times = np.linspace(0.0, end, n)
            stereo = payload.get("system") == "stereo"
            if stereo:
                sp = split_racemic(params, float(payload.get("formation_share", 0.0)))
                system, analytes = stereo_system(sp), STEREO_ANALYTES
            else:
                system, analytes = racemic_system(params), ANALYTES
            r = simulate(times, doses, params, system)
            conc = {a: r.concentration(a) for a in analytes}

            occupancies, notes = {}, {}
            if stereo:
                for target in TARGETS:
                    occ = occupancy(conc, target, kp_uu=float(payload.get("kp_uu", 1.0)))
                    occupancies[target] = np.round(occ.theta, 6).tolist()
                    notes[target] = occ.summary()

            out.append({
                "name": payload.get("name", "scenario"),
                "times": np.round(times, 4).tolist(),
                "system": "stereo" if stereo else "racemic",
                "series": {a: np.round(c, 6).tolist() for a, c in conc.items()},
                "occupancy": occupancies,
                "occupancy_notes": notes,
                "doses": [{"time_h": d.time_h, "formulation": d.formulation} for d in doses],
                "summary": {a: summarize(times, c) for a, c in conc.items()},
                "mass_balance_error": float(
                    np.abs(r.mass_balance() - r.dose_total).max() / r.dose_total),
            })
        return jsonify({"scenarios": out})

    @app.get("/api/study/<path:study_id>")
    def api_study(study_id):
        s = studies.get(study_id)
        if s is None:
            return jsonify({"error": "unknown study"}), 404
        return jsonify({
            "study_id": s.study_id,
            "formulation": s.formulation,
            "protocol": s.protocol,
            "doses": [{"time_h": t, "mg_base": mg} for t, mg in s.schedule],
            "observed": {a: {"time_h": t.tolist(), "conc": c.tolist()}
                         for a, (t, c) in s.profiles.items()},
        })

    @app.errorhandler(ValueError)
    def bad_request(e):
        return jsonify({"error": str(e)}), 400

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
