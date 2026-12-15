import pandas as pd, numpy as np, math, re, json

P = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_time_fc\input\test.parquet'
df = pd.read_parquet(P)
COV = ('[M+H]+', '[M+Na]+')

def instr_family(s):
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return 5
    t = str(s).lower()
    if 'timstof' in t: return 0
    if ('orbitrap' in t or 'qft' in t or 'ftms' in t or 'hybrid ft' in t or 'itft' in t
            or 'exactive' in t or 'ft-icr' in t or 'fticr' in t): return 1
    if 'tof' in t: return 2
    if 'trap' in t or 'qit' in t or 'lit' in t: return 3
    if 'qq' in t or 'quattro' in t or 'triple' in t: return 4
    return 5

def instr_token(r):
    return 'Orbitrap' if instr_family(r.instrument_type) == 1 else 'QTOF'

def ce_of(r):
    units = getattr(r, 'collision_energy_orig_units', None)
    if units == 'NCE':
        v = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(getattr(r, 'collision_energy_orig', None)))]
        return float(np.mean(v)) if v else float('nan')
    ev = getattr(r, 'collision_energy_ev', None)
    try:
        arr = list(ev) if ev is not None else []
    except TypeError:
        arr = []
    arr = [float(x) for x in arr if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(arr)) if arr else float('nan')

def ce_bucket(ce):
    if not np.isfinite(ce):
        return float('nan')
    return max(float(np.round(ce / 5.0) * 5.0), 5.0)

def is_pos(r):
    md = r.ionization_mode
    return bool((md == 1) or (isinstance(md, str) and md.lower() in ('positive', 'pos', '+', '1')))

per = {}
for r in df.itertuples(index=False):
    per.setdefault(str(r.molecule_id), []).append(r)

def conds(rows):
    s = set()
    for r in rows:
        ceb = ce_bucket(ce_of(r))
        if np.isfinite(ceb):
            s.add((r.adduct, instr_token(r), ceb))
        else:
            for ce in (20.0, 40.0, 60.0):
                s.add((r.adduct, instr_token(r), ce))
    return len(s)

rows_out = []
for mid, rows in per.items():
    cov = [r for r in rows if is_pos(r) and r.adduct in COV]
    h = [r for r in rows if is_pos(r) and r.adduct == '[M+H]+']
    prox = [r for r in rows if is_pos(r) and r.adduct in ('[M+NH4]+', '[M-H2O+H]+')]
    gl_rows = h if h else prox
    rows_out.append(dict(mid=mid, n_spec=len(rows), ice_cov=len(cov), ice_cond=conds(cov),
                         gl_cond=conds(gl_rows), gl_path=('h' if h else ('proxy' if prox else 'none')),
                         adducts=tuple(sorted({r.adduct for r in rows}))))

import collections
print('mols', len(rows_out))
print('no ICE covered:', sum(1 for x in rows_out if x['ice_cov'] == 0))
no_ice = [x for x in rows_out if x['ice_cov'] == 0]
print('  of those, GL path:', collections.Counter(x['gl_path'] for x in no_ice))
print('  adduct sets:', collections.Counter(x['adducts'] for x in no_ice))
four = [x for x in rows_out if x['ice_cov'] == 0 and x['gl_path'] == 'none']
print('4P fallback population (no ICE and no GL):', len(four))
print('ICE cond sum', sum(x['ice_cond'] for x in rows_out), 'GL cond sum', sum(x['gl_cond'] for x in rows_out))
print('cands=25: ICE jobs', 25*sum(x['ice_cond'] for x in rows_out), 'GL jobs', 25*sum(x['gl_cond'] for x in rows_out))
print('max ice_cond', max(x['ice_cond'] for x in rows_out))
print('gl_path counter all', collections.Counter(x['gl_path'] for x in rows_out))
