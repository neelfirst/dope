"""Command line interface. Shares the engine with the Flask application."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from . import calibrate
from .data import TEST_STUDIES, TRAIN_STUDIES, load_studies
from .engine import Dose, simulate
from .nca import summarize
from .params import (ALL_FORMULATIONS, BRANCHING_PRESET_SOURCES, BRANCHING_PRESETS,
                     FORMULATION_PROVENANCE, OPEN_ASSUMPTIONS, Parameters, preset, provenance_table)
from .pd import occupancy
from .species import racemic_system
from .stereo import (PARENTAGE, STEREO_PROVENANCE, load_digitized_profiles, split_racemic,
                     stereo_system)
from .units import ANALYTE_LABEL, label_mg_to_nmol

ANALYTES = ("bup", "ohb", "thb", "ehb")
STEREO_ANALYTES = ("bup_R", "bup_S") + tuple(PARENTAGE)


def _parse_dose(token: str) -> Dose:
    """`time@mg@formulation`, e.g. `0@300@XL`."""
    parts = token.split("@")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"expected time@mg@formulation, got {token!r}")
    t, mg, form = float(parts[0]), float(parts[1]), parts[2].upper()
    if form not in ALL_FORMULATIONS:
        raise argparse.ArgumentTypeError(f"unknown formulation {form!r}; have {sorted(ALL_FORMULATIONS)}")
    return Dose(t, label_mg_to_nmol(mg), form)


def _schedule(args) -> list:
    if args.dose:
        return sorted(args.dose, key=lambda d: d.time_h)
    amount = label_mg_to_nmol(args.mg)
    return [Dose(args.start + i * args.interval, amount, args.formulation.upper())
            for i in range(args.repeat)]


def _parameters(args) -> Parameters:
    params = calibrate.load() if args.fitted else preset(args.branching)
    if args.config:
        params = params.with_values(**json.loads(Path(args.config).read_text()))
    for item in args.set or []:
        key, value = item.split("=", 1)
        params = params.with_values(**{key: float(value)})
    return params


def cmd_simulate(args):
    params = _parameters(args)
    doses = _schedule(args)
    end = args.until or (doses[-1].time_h + 72.0)
    times = np.linspace(0.0, end, args.points)

    if args.system == "stereo":
        sp = split_racemic(params, args.formation_share)
        system, analytes = stereo_system(sp), STEREO_ANALYTES
    else:
        system, analytes = racemic_system(params), ANALYTES
    result = simulate(times, doses, params, system)

    stats = {a: summarize(times, result.concentration(a)) for a in analytes}
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_h"] + [f"{a}_nmol_per_l" for a in analytes])
            for i, t in enumerate(times):
                w.writerow([f"{t:.4f}"] + [f"{result.concentration(a)[i]:.6g}" for a in analytes])
    if args.plot:
        from .plots import profile_figure
        observed = load_digitized_profiles() if args.overlay_masters else None
        fig = profile_figure(result, analytes=analytes, observed=observed, logy=args.log, doses=doses,
                             title=f"{len(doses)} dose(s), {args.branching} branching, "
                                   f"{args.system} structure")
        fig.savefig(args.plot, dpi=150)

    print(f"doses: {len(doses)}  total {sum(d.amount_nmol for d in doses) / 1e6:.4g} mmol base")
    print(f"{'analyte':30s} {'Cmax nM':>10s} {'Tmax h':>8s} {'AUC nM*h':>12s} {'t1/2 h':>8s}")
    for a in analytes:
        st = stats[a]
        print(f"{ANALYTE_LABEL[a]:30s} {st['cmax']:10.1f} {st['tmax']:8.2f} {st['auc']:12.0f} "
              f"{st['terminal_half_life_h']:8.1f}")
    mb = np.abs(result.mass_balance() - result.dose_total).max() / result.dose_total
    print(f"relative mass-balance error: {mb:.2e}")

    for target in args.occupancy or []:
        conc = {a: result.concentration(a) for a in analytes}
        occ = occupancy(conc, target, kp_uu=args.kp_uu)
        print(f"\n{occ.summary()}")
        print(f"{'  contributor':30s} {'peak share':>11s}")
        for a, share in sorted(occ.contributions.items(), key=lambda kv: -kv[1].max()):
            print(f"  {ANALYTE_LABEL[a]:28s} {share.max():10.1%}")
    return 0


def cmd_params(args):
    params = _parameters(args)
    print(f"{'parameter':12s} {'value':>12s}  {'kind':9s} unit / source")
    for name, value, unit, kind, source, uncertainty in provenance_table(params):
        print(f"{name:12s} {value:12.5g}  {kind:9s} {unit}")
        if source:
            print(f"{'':23s}   source: {source}")
        if uncertainty:
            print(f"{'':23s}   uncertainty: {uncertainty}")
    print(f"\nf_sink (derived) = {params.f_sink:.4g}")
    print("\nformulations (Weibull dissolution):")
    for name, kernel in ALL_FORMULATIONS.items():
        prov = FORMULATION_PROVENANCE.get(name)
        detail = getattr(kernel, "t50_h", None)
        shown = f"t50={detail * 60:.2f} min, shape={kernel.shape:.4g}" if detail else "instantaneous"
        print(f"  {name:9s} {shown}" + (f"  [{prov.kind}] {prov.source}" if prov else ""))
    print("\nbranching presets:")
    for name, values in BRANCHING_PRESETS.items():
        print(f"  {name:7s} {values}")
        print(f"          {BRANCHING_PRESET_SOURCES[name]}")
    print("\nstereoisomer split (used by --system stereo):")
    for key, prov in STEREO_PROVENANCE.items():
        print(f"  {key:12s} [{prov.kind}] {prov.unit}")
        print(f"               source: {prov.source}")
        if prov.uncertainty:
            print(f"               uncertainty: {prov.uncertainty}")
    print("\nopen assumptions:")
    for key, text in OPEN_ASSUMPTIONS.items():
        print(f"  [{key}] {text}")
    return 0


def cmd_studies(args):
    studies = load_studies()
    print(f"{'study':42s} {'form':5s} {'doses':>5s} {'window h':>16s}  analytes")
    for sid, s in sorted(studies.items()):
        lo, hi = s.observation_window()
        tag = "train" if sid in TRAIN_STUDIES else ("test" if sid in TEST_STUDIES else "")
        print(f"{sid[:42]:42s} {s.formulation:5s} {s.n_doses:5d} {lo:7.1f}-{hi:7.1f}  "
              f"{','.join(sorted(s.profiles)):20s} {tag}")
    return 0


def cmd_fit(args):
    params, train, test = calibrate.main(args.branching)
    print(json.dumps({"train": train, "test": test}, indent=2))
    print(f"\nwritten to {calibrate.FIT_PATH}")
    return 0


def cmd_validate(args):
    studies = load_studies()
    params = _parameters(args)
    groups = {"train": TRAIN_STUDIES, "test": TEST_STUDIES}
    selected = groups[args.split] if args.split != "all" else TRAIN_STUDIES + TEST_STUDIES
    rows = calibrate.evaluate([studies[s] for s in selected], params)
    rep = calibrate.report(rows, args.split)
    print(json.dumps(rep, indent=2))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["study_id", "analyte", "cmax_pred", "cmax_obs", "cmax_fold",
                        "tmax_pred", "tmax_obs", "auc_pred", "auc_obs", "auc_fold"])
            for r in rows:
                w.writerow([r.study_id, r.analyte, f"{r.cmax_pred:.5g}", f"{r.cmax_obs:.5g}",
                            f"{r.cmax_fold:.4g}", f"{r.tmax_pred:.4g}", f"{r.tmax_obs:.4g}",
                            f"{r.auc_pred:.5g}", f"{r.auc_obs:.5g}", f"{r.auc_fold:.4g}"])
    if args.plot:
        from .plots import goodness_of_fit_figure, validation_grid
        goodness_of_fit_figure(rows, f"{args.split} set").savefig(args.plot, dpi=150)
        grid_path = Path(args.plot).with_name(Path(args.plot).stem + "_profiles.png")
        predictions = {s: calibrate.predict(studies[s], params) for s in selected}
        validation_grid([studies[s] for s in selected], predictions,
                        title=f"{args.split} set: lines = model, circles = digitized observations"
                        ).savefig(grid_path, dpi=130)
        print(f"wrote {args.plot} and {grid_path}")
    return 0


def cmd_serve(args):
    from .webapp.app import create_app
    create_app().run(host=args.host, port=args.port, debug=args.debug)
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="bupropion",
        description="Reduced-order pharmacokinetic model of oral bupropion and its three active "
                    "metabolites. Research tool only: simulated concentrations do not support any "
                    "inference about therapeutic equivalence, clinical efficacy or dosing safety.")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--branching", default="marok", choices=sorted(BRANCHING_PRESETS),
                        help="molar formation-fraction preset (default: marok)")
        sp.add_argument("--fitted", action="store_true",
                        help="start from data/fitted_parameters.json instead of the preset defaults")
        sp.add_argument("--config", help="JSON file of parameter overrides")
        sp.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override one parameter; repeatable")

    s = sub.add_parser("simulate", help="simulate a dosing sequence")
    add_common(s)
    s.add_argument("--dose", action="append", type=_parse_dose, metavar="TIME@MG@FORM",
                   help="explicit dose, repeatable; mg is the labelled hydrochloride dose")
    s.add_argument("--mg", type=float, default=300.0)
    s.add_argument("--formulation", default="XL", choices=sorted(ALL_FORMULATIONS))
    s.add_argument("--interval", type=float, default=24.0)
    s.add_argument("--repeat", type=int, default=1)
    s.add_argument("--start", type=float, default=0.0)
    s.add_argument("--until", type=float)
    s.add_argument("--points", type=int, default=1200)
    s.add_argument("--log", action="store_true", help="logarithmic concentration axis")
    s.add_argument("--system", default="racemic", choices=("racemic", "stereo"),
                   help="compartment structure: four analytes or the eight stereoisomers")
    s.add_argument("--formation-share", type=float, default=0.0, dest="formation_share",
                   help="stereo only: how much of each measured isomer ratio is attributed to "
                        "stereoselective formation rather than elimination, 0 to 1 (default 0)")
    s.add_argument("--occupancy", action="append", choices=("DAT", "NET"),
                   help="report transporter occupancy from free plasma concentrations; repeatable")
    s.add_argument("--kp-uu", type=float, default=1.0, dest="kp_uu",
                   help="unbound brain-to-plasma ratio applied to every analyte (default 1, "
                        "because none has been measured in humans)")
    s.add_argument("--overlay-masters", action="store_true", dest="overlay_masters",
                   help="plot the digitized Masters 2016 Figure 1 points alongside the curves; "
                        "they are a single 100 mg IR dose in a different cohort")
    s.add_argument("--csv")
    s.add_argument("--plot")
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("params", help="print the parameter table with provenance")
    add_common(s)
    s.set_defaults(func=cmd_params)

    s = sub.add_parser("studies", help="list the digitized OSP studies")
    s.set_defaults(func=cmd_studies)

    s = sub.add_parser("fit", help="run the staged calibration and save the result")
    s.add_argument("--branching", default="marok", choices=sorted(BRANCHING_PRESETS))
    s.set_defaults(func=cmd_fit)

    s = sub.add_parser("validate", help="score the model against the digitized data")
    add_common(s)
    s.add_argument("--split", default="test", choices=["train", "test", "all"])
    s.add_argument("--csv")
    s.add_argument("--plot")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("serve", help="run the Flask application")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=5000)
    s.add_argument("--debug", action="store_true")
    s.set_defaults(func=cmd_serve)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
