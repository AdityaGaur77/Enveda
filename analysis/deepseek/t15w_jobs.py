import pandas as pd, numpy as np, json, math, re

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

def nce(s):
    v = [float(x) for x in re.findall(r'[0-9]+\.?[0-9]*', str(s))]
    return float(np.mean(v)) if v else float('nan')

def ce_of(r):
    units = getattr(r, 'collision_energy_orig_units', None)
    if units == 'NCE':
        return nce(getattr(r, 'collision_energy_orig', None))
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
    b = float(np.round(ce / 5.0) * 5.0)
    return max(b, 5.0)

def is_covered(r):
    md = r.ionization_mode
    pos = (md == 1) or (isinstance(md, str) and md.lower() in ('positive', 'pos', '+', '1'))
    return bool(pos and r.adduct in COV)

per = {}
for r in df.itertuples(index=False):
    per.setdefault(str(r.molecule_id), []).append(r)

ice_cond, gl_cond = {}, {}
for mid, rows in per.items():
    cov = [r for r in rows if is_covered(r)]
    cond = set()
    for r in cov:
        ceb = ce_bucket(ce_of(r))
        if np.isfinite(ceb):
            cond.add((r.adduct, instr_token(r), ceb))
        else:
            for ce in (20.0, 40.0, 60.0):
                cond.add((r.adduct, instr_token(r), ce))
    ice_cond[mid] = len(cond)
    # GL H1N1: only [M+H]+ spectra if any, else None (proxy) -- proxy would still add jobs; count h-only
    h = [r for r in rows if r.ionization_mode == 'positive' and r.adduct == '[M+H]+']
    if h:
        c2 = set()
        for r in h:
            ceb = ce_bucket(ce_of(r))
            if np.isfinite(ceb):
                c2.add((r.adduct, instr_token(r), ceb))
            else:
                for ce in (20.0, 40.0, 60.0):
                    c2.add((r.adduct, instr_token(r), ce))
        gl_cond[mid] = len(c2)
    else:
        gl_cond[mid] = None  # proxy path, ~= covered count

ic = np.array([v for v in ice_cond.values()])
print('molecules', len(per))
print('ICE: covered-mol count', int((ic > 0).sum()), ' cond/mol median', np.median(ic), 'mean', ic.mean(), 'max', ic.max())
print('ICE cond distribution', dict(zip(*np.unique(ic, return_counts=True))))
gc = np.array([v for v in gl_cond.values() if v is not None])
print('GL: h-only mols', len(gc), 'median', np.median(gc), 'mean', gc.mean(), 'max', gc.max())
print('GL cond dist', dict(zip(*np.unique(gc, return_counts=True))))
print('GL proxy mols', sum(1 for v in gl_cond.values() if v is None))

for cands in (25, 24.6, 20, 15, 10):
    ij = sum(cands * c for c in ice_cond.values())
    gj = sum(cands * c for c in gl_cond.values() if c is not None) + sum(cands * max(1, ice_cond[m]) for m, v in gl_cond.items() if v is None)
    print(f'cands={cands}: ICE jobs={ij:,.0f}  GL jobs={gj:,.0f}')
