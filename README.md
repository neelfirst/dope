# Bupropion reduced-order pharmacokinetic model

A small, interpretable compartmental model of oral bupropion and its three active
metabolites — hydroxybupropion, threohydrobupropion and erythrohydrobupropion — for
IR, SR and XL formulations with arbitrary dose amounts, times and repeated dosing.

**Research model. Not a dosing tool.** Simulated concentrations do not support any
inference about therapeutic equivalence, clinical efficacy or dosing safety.

## Install and run

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q
.venv/bin/python -m bupropion simulate --mg 300 --formulation XL --repeat 14 --interval 24 \
    --until 360 --fitted --plot xl300.png --csv xl300.csv
.venv/bin/python -m bupropion serve          # http://127.0.0.1:5000
```

Other commands: `params` (parameter table with provenance and open assumptions),
`studies` (the digitized study list), `fit` (re-run calibration), `validate --split test --plot gof.png`.

Dose amounts are the labelled bupropion **hydrochloride** dose in mg. The engine converts
to free base (×0.868) and then to nmol; all internal state is molar.

## Structure

```
bupropion/species.py     compartment graph -> state-transition matrix
bupropion/absorption.py  formulation release kernels (Weibull, Erlang, first-order)
bupropion/engine.py      solve_ivp driver, dose events, superposition path
bupropion/params.py      parameters, provenance, branching presets, open assumptions
bupropion/calibrate.py   staged least squares + held-out scoring
bupropion/nca.py         Cmax, Tmax, AUC, GMFE, MRD
bupropion/data.py        loader for the digitized observations
bupropion/stereo.py      eight-stereoisomer structure and the racemic -> stereo split
bupropion/pd.py          transporter potency table and the occupancy proxy
bupropion/plots.py       matplotlib figures
bupropion/cli.py         argparse interface
bupropion/webapp/        Flask + Plotly
data/osp/                1545 digitized points, 46 studies
data/masters2016/        Masters 2016 Tables 1 and 3, and Figure 1 digitized
data/transporter_potency.csv  DAT and NET IC50 per stereoisomer
data/free_fraction.csv   plasma unbound fraction per analyte
scripts/extract_osp.py   regenerates data/osp from the OSP model export
scripts/digitize_masters.py  regenerates data/masters2016/figure1_profiles.csv
```

`engine` does not import `plots`, `cli` or `webapp`. Both interfaces call
`engine.simulate(times, doses, params, system)`.

## Model

Two-compartment parent, one compartment per metabolite, four elimination sinks.
Formation is molar and 1:1.

```
solid --F_diss(t)--> gut --ka--> |                    (1-E_pre)
                                 +--> parent central <----> parent peripheral
                                 |        | k10 x f_m
                                 |  E_pre x f_m
                                 v        v
                            hydroxy- / threo- / erythrohydrobupropion --k_el--> sinks
```

The parent needs two compartments because the digitized profiles are biexponential: the
local half-life of bupropion rises from about 2 h at 1–4 h post-dose to about 21 h at
24–48 h (Kharasch 2019 IR 150 mg, Hsyu 1997, Hogeland 2007, Gao 2012). A single terminal
half-life does not characterise its disposition.

Formulations enter only through the Weibull dissolution kernel, taken from the OSP model:

| formulation | t₅₀ (min) | shape | class |
|---|---|---|---|
| IR | 3.12 | 0.746 | fitted to plasma |
| SR | 100.0 | 1.003 | fitted to plasma |
| XL | 230.0 | 1.880 | from in vitro dissolution |

The undissolved reservoir is recovered algebraically (`dose × F(t) − absorbed`) so the
right-hand side never evaluates a Weibull density, which diverges at the dose time when the
shape parameter is below 1.

## Data

`data/osp/` is extracted from the
[Open Systems Pharmacology Bupropion-Model](https://github.com/Open-Systems-Pharmacology/Bupropion-Model)
(`Bupropion-Model.json`, PK-Sim 9.1, GPLv2), published as Marok et al. 2021,
*Pharmaceutics* 13:331. That export carries the clinical concentration-time data digitized
from the original reports together with each simulation's dosing protocol, formulation and
population: 111 datasets, 1545 points, 46 studies, all four analytes.

Calibration uses single-dose data only (Connarn 2017 IR 75/100, SR 100/150, ER 150/300;
Kharasch 2019 IR 150 `*1/*1`). The steady-state studies (Patent 1a/1b/3, Posner 1985,
Benowitz 2013) and the other formulations and populations are held out and predicted
without refitting.

## Calibration result

Held out means predicted without refitting: steady-state multiple-dose studies, other
formulations, other populations and other dose levels.

| set | profiles | GMFE AUC | GMFE Cmax | within 2-fold (AUC / Cmax) |
|---|---|---|---|---|
| train (single dose) | 26 | 1.21 | 1.24 | 26/26 · 26/26 |
| **held out** | **37** | **1.19** | **1.21** | **36/37 · 36/37** |

Per analyte on the held-out set: bupropion 1.26 / 1.35, hydroxybupropion 1.16 / 1.17,
threohydrobupropion 1.15 / 1.11, erythrohydrobupropion 1.16 / 1.13 (AUC / Cmax GMFE). Mean
absolute Tmax error 1.7 h for parent and 1.7–2.8 h for the metabolites.

For scale, the whole-body PBPK model these data come from reports GMFE 1.31 (AUC) and 1.29
(Cmax) with 121/124 profiles within 2-fold over a larger study set. The two are not directly
comparable — different studies, and that model also covers drug–gene and drug–drug
interactions this one does not — but a nine-state model is not far off on plain disposition.

The one held-out profile outside 2-fold is **Posner 1985** parent (2.57-fold). Its
hydroxybupropion/parent molar AUC ratio is 38.8 against 11.8–15.7 everywhere else, so its
1985 parent assay reads low relative to every later study. **Hsyu 1997** parent Cmax is the
other near-miss (2.40-fold); the OSP export assigns that study the ER kernel although the
report describes a sustained-release tablet, and this model keeps the OSP assignment.

Implied steady-state molar AUC ratios to parent, from `f_m · CL_p / CL_m` — never read in
the other direction:

| metabolite | implied | observed (OSP steady-state studies) | label |
|---|---|---|---|
| hydroxybupropion | 11.2 | 11.8–15.7 | ~13 |
| threohydrobupropion | 6.6 | 6.2–6.8 | ~7 |
| erythrohydrobupropion | 1.27 | 1.3–1.4 | ~1.4 |

Fitted parent disposition: α half-life 1.8 h, β half-life 24.4 h, CL/F 151 L/h,
V_c/(1−E_pre) 807 L, absorption lag 0.22 h, E_pre 0.67.

Two findings worth stating plainly:

- **`ka` sits on its upper bound (12 /h).** Absorption is dissolution-rate-limited in this
  model: all formulation dependence lives in the Weibull kernel, and the gut-wall step is
  effectively instantaneous. `ka` and `t_lag` are partly redundant.
- **`E_pre` earns its place.** Pinned at 0 the held-out GMFE is 1.70 with 21/37 within
  2-fold; fitted it is 1.19 with 36/37. The parent profile constrains only
  `V_c/(1−E_pre)`, which a pinned-value scan recovers as 800–840 L at every `E_pre`
  (`scripts/epre_scan.py`), so `V_c` is fitted through that ratio. What `E_pre` buys is
  metabolite *timing*: it controls how much metabolite formation is delayed by the parent's
  slow β-phase, and the data want little delay. Read it as a shape parameter, not a measured
  extraction ratio.

Metabolite elimination rates are **not** fitted. Only one training study is sampled beyond
24 h for hydroxybupropion and none is for the other two, so fitting those rates drove the
implied hydroxybupropion steady-state ratio to 27 against an observed 11.8–15.7. They are
fixed at the label half-lives (20, 37, 33 h) and only the apparent volumes are fitted.

## Parameter classification

`python -m bupropion params` prints every parameter with its unit, source, uncertainty and
one of:

- **measured** — reported experimental observation
- **fitted** — estimated here, or by a cited model, against clinical plasma data
- **assumed** — set by judgement; not estimable from the available data

## Scientific caveats

Run `python -m bupropion params` for the full list. The three that matter most:

1. **The molar branch fractions are irreconcilable between sources.** Marok 2021 fits
   f(CYP2B6 → hydroxybupropion) = 0.58 to human plasma; Sager 2016 measures 0.21 in human
   liver S9 with threohydrobupropion dominant at 0.68; Turpeinen 2005 infers 0.26–0.40
   clinically. The default is Marok because the validation data are plasma. Switch with
   `--branching sager`, and re-run `python -m bupropion fit --branching sager` first: the
   shipped volumes were calibrated under the Marok fractions, and swapping the fractions
   without refitting changes the metabolite curves by several fold.
2. **F is unknown.** Bupropion has no human intravenous reference dose, so only `V/F`,
   `CL/F` and `f_m/CL_m` are identifiable from plasma. The fractions are therefore fixed
   from an external source and the metabolite clearances are fitted. Reading `f_m` off a
   plasma AUC ratio would conflate it with `CL_m`, because
   `AUC_m/AUC_p = f_m · CL_p / CL_m`.
3. **Observed metabolite/parent AUC ratios span a factor of three between studies**
   (hydroxybupropion: OSP Patent/Benowitz 11.8–15.7, label ~13, Kharasch 2019 23.3,
   Posner 1985 38.8). No single parameter set reproduces all of them.

## Stereoisomers

Eight species circulate. The amine-bearing carbon of bupropion survives both reactions, so
the two branches are disjoint:

```
R-bupropion -> (2R,3R)-hydroxybupropion, (1R,2R)-threo-, (1S,2R)-erythrohydrobupropion
S-bupropion -> (2S,3S)-hydroxybupropion, (1S,2S)-threo-, (1R,2S)-erythrohydrobupropion
```

`stereo.stereo_system` builds those 18 states and the same engine runs them. Absorption is
achiral, so the dissolution kernel, `ka`, `t_lag` and `f_abs` carry over unchanged and the
dose splits 50/50 in moles.

`stereo.split_racemic` turns the fitted racemic parameters into that structure using the
measured exposure ratios of Masters 2016 Table 1 (R/S 6.02, RR/SS-hydroxy 64.5,
RR/SS-threo 3.86, SR/RS-erythro 6.39). Three facts constrain four unknowns per metabolite
pair — formation is conserved, the measured ratio must come out, and the racemic model's
own exposure must come out — so one knob closes it:

```
--formation-share 0   the whole ratio is stereoselective elimination
--formation-share 1   the whole ratio is stereoselective formation
```

Every setting reproduces the racemic exposures exactly (`tests/test_stereo.py`), and with
the two enantiomers made identical the stereo model collapses onto the racemic one to
1e-6. The useful range is narrow and that is a result: **above a formation share of about
0.10 (Marok fractions) or 0.05 (Sager), the R enantiomer would have to send more than all
of its elimination to the three measured metabolites.** The observed stereoisomer exposure
ratios cannot come mostly from stereoselective formation at either published branch-fraction
set. `split_racemic` raises with the arithmetic rather than clamping.

```bash
python -m bupropion simulate --fitted --system stereo --mg 300 --formulation XL \
    --interval 24 --repeat 14 --until 336 --occupancy DAT --occupancy NET
python -m bupropion simulate --fitted --system stereo --mg 100 --formulation IR \
    --until 72 --log --overlay-masters --plot figures/stereo_single_ir100.png
```

The web application has the same switch under **Model → structure**, with the occupancy
traces on a second axis.

### Pharmacodynamic proxy

`pd.occupancy` is post-processing on concentration arrays; it adds no state and cannot
change the kinetics. For one transporter,

```
theta = 1 - prod_i (1 - C_u,i / (C_u,i + IC50_i)),   C_u,i = fu_i * Kp_uu,i * C_i
```

which is competitive inhibition of one site by several ligands at once. Unbound fractions
come from the Wellbutrin XL label (bupropion 84% bound; hydroxybupropion "similar";
threohydrobupropion "about half"). `Kp_uu` is 1 because no human value has been measured
for any of the eight, not because 1 is likely.

Six of the eight stereoisomers have never been assayed at DAT or NET. They are returned in
`omitted`, separately from `(2R,3R)`-hydroxybupropion which was measured and found inactive
at DAT, so every reported occupancy carries the list of what it left out.

This is the reason the potency table is keyed by stereoisomer rather than by analyte:
(2R,3R)-hydroxybupropion is 98% of circulating hydroxybupropion and does not inhibit DAT,
so scoring total hydroxybupropion against the (2S,3S) potency overstates DAT occupancy by
more than fourfold. That failure is pinned by a test.

### Masters 2016 Figure 1

`scripts/digitize_masters.py` recovers the eight concentration-time profiles from the
published figure. Calibration is taken from each panel's own axis furniture. At the
figure's 3.61 px/h the samples before 6 h are under 4 px apart and their markers physically
overlap, so only 6 h onward is recoverable; `data/masters2016/table1_nca.csv` carries the
Cmax, Tmax, AUC and half-life the authors reported.

Where the racemic trace and the dominant isomer are drawn on top of each other the shared
value is recorded for both and the point is flagged `superimposed`, so it is an upper bound
on the dominant isomer rather than a reading of it. The digitization is checked against the
authors' own non-compartmental analysis: for the three elimination-rate-limited metabolites
the tail of the digitized mean curve recovers their terminal half-life to within 20%
(19.3, 45.5 and 24.2 h), and the isomer ratios at 24 h land within twofold of the Table 1
AUC ratios. The minor isomers at 48-72 h sit near the assay limit, where the mean curve
flattens and the digitized tail half-life runs 2-6 times longer than the published value;
those points carry the least weight.

## Trivially swappable steps

Each of these is one argument or one data file, with nothing else to change:

| what | how | what breaks if you skip the rest |
|---|---|---|
| branch fractions | `--branching sager` | the volumes were fitted under Marok; re-run `fit` |
| formation vs elimination stereoselectivity | `--formation-share 0..0.1` | nothing; exposures are preserved |
| chiral inversion | `StereoParameters.with_inversion(R_to_S, S_to_R)` | the closed-form split no longer holds exactly; refit |
| transporter potencies | edit `data/transporter_potency.csv` | nothing; a blank IC50 means never assayed |
| unbound fractions | edit `data/free_fraction.csv` | nothing |
| brain penetration | `--kp-uu`, or a per-analyte mapping to `pd.occupancy` | nothing |
| a new transporter | add rows with a new `target` value | nothing; `--occupancy` lists the choices |
| release kernel | add to `params.EXTRA_FORMULATIONS` | nothing; dose tokens take the new name |
| compartment structure | a new builder returning a `LinearSystem` | nothing; the engine is structure-agnostic |
| measured exposure ratios | `split_racemic(p, auc_ratios=..., half_lives=...)` | nothing |

Chiral inversion is the one hypothesis deliberately left switchable rather than decided:
Masters' sustained R/S ratio near 6 argues against it in vivo, Bamfo 2023 reports complete
racemization in vitro. It is off by default, and turning it on moves the parent AUC ratio
monotonically toward 1 (`tests/test_stereo.py`).

### Not done

The stereo structure is seeded, not fitted. The eight digitized profiles and Table 1 are in
the repository, but no stereo-specific least-squares run has been made, so the absolute
levels inherit the racemic calibration: against the Masters cohort, whose racemic CL/F is
312 L/h against this model's 151 L/h, parent and metabolites are over-predicted about
twofold while the ratios are correct by construction.
