"""Extract digitized observed data + study design from the OSP Bupropion-Model export."""
import json, csv, sys, os, re

SRC, OUTDIR = sys.argv[1], sys.argv[2]
d = json.load(open(SRC))
os.makedirs(OUTDIR, exist_ok=True)

ANALYTE = {'Bupropion': 'bup', 'Hydroxybupropion': 'ohb',
           'Threohydrobupropion': 'thb', 'Erythrohydrobupropion': 'ehb'}
TO_MG_PER_L = {'mg/l': 1.0, 'ng/ml': 1e-3, 'µmol/l': None}

def schedule(proto):
    """Return list of (time_h, dose_mg_base) from a PK-Sim protocol."""
    def items(params):
        return {p['Name']: p.get('Value') for p in params}
    out = []
    if 'Parameters' in proto:
        p = items(proto['Parameters'])
        t0, dose = p.get('Start time', 0.0), p['InputDose']
        di = proto.get('DosingInterval', 'Single')
        m = re.match(r'DI_(\d+)', di or '')
        if m:
            step = float(m.group(1))
            t = t0
            while t <= p.get('End time', t0) + 1e-9:
                out.append((t, dose)); t += step
        else:
            out.append((t0, dose))
    for s in proto.get('Schemas', []):
        sp = items(s.get('Parameters', []))
        base, n = sp.get('Start time', 0.0), int(sp.get('NumberOfRepetitions', 1) or 1)
        step = sp.get('TimeBetweenRepetitions', 0.0) or 0.0
        for r in range(n):
            for it in s['SchemaItems']:
                ip = items(it['Parameters'])
                out.append((base + r * step + ip.get('Start time', 0.0), ip['InputDose']))
    return sorted(out)

# study registry from simulations
studies, obs2study = [], {}
for sim in d['Simulations']:
    cmp_ = next((c for c in sim['Compounds'] if c['Name'] == 'Bupropion'), None)
    if not cmp_ or not cmp_.get('Protocol'):
        continue
    proto = cmp_['Protocol']
    form = proto['Formulations'][0]['Name'] if proto.get('Formulations') else '?'
    pdef = next(p for p in d['Protocols'] if p['Name'] == proto['Name'])
    sch = schedule(pdef)
    sid = sim['Name']
    studies.append(dict(study_id=sid, individual=sim.get('Individual', ''),
                        protocol=proto['Name'], formulation=form,
                        n_doses=len(sch), dose_mg_base=sch[0][1] if sch else '',
                        first_dose_h=sch[0][0] if sch else '',
                        last_dose_h=sch[-1][0] if sch else '',
                        schedule_h=';'.join(f'{t:g}@{dz:g}' for t, dz in sch)))
    for od in sim.get('ObservedData', []):
        obs2study[od if isinstance(od, str) else od.get('Name', '')] = sid

rows = []
for o in d['ObservedData']:
    ep = {p['Name']: p.get('Value') for p in o.get('ExtendedProperties', [])}
    analyte = ANALYTE.get(ep.get('Molecule'))
    name = o['Name']
    # Kharasch 2008b mislabels its hydroxybupropion series as Bupropion
    if analyte == 'bup' and 'Hydroxybupropion' in name:
        analyte = 'ohb'
    col = o['Columns'][0]
    mw = col['DataInfo'].get('MolWeight')
    unit, vals = col['Unit'], col['Values']
    times = o['BaseGrid']['Values']
    sd = next((rc['Values'] for rc in col.get('RelatedColumns', [])
               if rc['DataInfo'].get('AuxiliaryType', '').endswith('StdDev')), None)
    nmatch = re.search(r'\(n=(\d+)\)', name)
    for i, (t, v) in enumerate(zip(times, vals)):
        if unit == 'µmol/l':
            nmol = v * 1000.0
        else:
            nmol = v * TO_MG_PER_L[unit] / mw * 1e6
        rows.append(dict(study_id=obs2study.get(name, ''), dataset=name, analyte=analyte,
                         time_h=round(t, 4), conc_nmol_per_l=round(nmol, 6),
                         raw_value=v, raw_unit=unit, mol_weight=mw,
                         sd_raw=(sd[i] if sd and i < len(sd) else ''),
                         n_subjects=int(nmatch.group(1)) if nmatch else ''))

with open(os.path.join(OUTDIR, 'studies.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(studies[0])); w.writeheader(); w.writerows(studies)
with open(os.path.join(OUTDIR, 'observations.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f'{len(studies)} studies, {len(rows)} observations')
unlinked = sorted({r['dataset'] for r in rows if not r['study_id']})
print('unlinked datasets:', len(unlinked))
for u in unlinked: print('   ', u)
