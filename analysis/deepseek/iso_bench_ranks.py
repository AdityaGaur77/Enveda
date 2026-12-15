"""Bench-side rank profile + column audit numbers for big_isomer.md (no rescoring)."""
import json
import os

import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(ROOT, 'work', 'isobench')
W = os.path.join(ROOT, 'analysis', 'deepseek', 'work')


def z(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0
    return o


mols = json.load(open(os.path.join(B, 'bench.json')))
MF = json.load(open(os.path.join(B, 'scores_metfrag.json')))
PR = json.load(open(os.path.join(W, 'iso_prop_scores.json')))

rows = []
for m in mols:
    if len(m['cands']) < 2:
        continue
    ti = next(k for k, c in enumerate(m['cands']) if c['truth'])
    pop = np.array([c['pop'] for c in m['cands']], float)
    pop = np.nan_to_num(pop, nan=np.nanmin(pop) if np.isfinite(pop).any() else 0.0)
    d = lambda dd: np.array([np.nan if dd.get(c['smiles']) is None else dd[c['smiles']] for c in m['cands']], float)
    rows.append(dict(ti=ti, pop=pop, mf=d(MF['metfrag'][m['mid']]), pr=d(PR['prop'][m['mid']]),
                     nf=d(PR['nfrag'][m['mid']]), n=len(m['cands'])))

for name, fn in (('pop', lambda r: r['pop']),
                 ('metfrag', lambda r: r['mf']),
                 ('prop', lambda r: r['pr']),
                 ('pop+metfrag', lambda r: z(r['pop']) + z(r['mf'])),
                 ('pop+metfrag_cap', lambda r: z(r['pop']) + z(r['mf'] / np.log1p(np.maximum(r['nf'], 1)))),
                 ('pop+prop', lambda r: z(r['pop']) + z(r['pr']))):
    rk, r1err, r2 = [], 0, 0
    for r in rows:
        s = np.asarray(fn(r), float)
        t = s[r['ti']]
        k = 1 + int((s > t).sum())
        rk.append(k)
        if k > 1:
            r1err += 1
            r2 += int(k == 2)
    rk = np.array(rk)
    print(f'{name:16s} top1 {np.mean(rk == 1):.3f}  top2 {np.mean(rk <= 2):.3f}  top5 {np.mean(rk <= 5):.3f} '
          f'MRR {np.mean(1 / rk):.3f} | rank-1 errors {r1err} ({r1err / len(rk):.1%}), of which rank-2 {r2 / r1err:.1%}')
print('\nn candidates: median', np.median([r['n'] for r in rows]))

# ---------------------------------------------------------------- test.parquet audit
t = pd.read_parquet(os.path.join(ROOT, 'data', 'test.parquet'))
g = t.groupby('molecule_id')
ce = t.collision_energy_ev.apply(lambda x: tuple(sorted({round(float(v), 1) for v in x})) if x is not None else ())
t = t.assign(ce=ce)
merged = t.ce.apply(lambda x: len(x) > 1)
print('\ntest rows', len(t), 'molecules', t.molecule_id.nunique())
print('rows with a merged multi-CE peak list:', int(merged.sum()),
      '| molecules whose every row is merged:', int(t.groupby('molecule_id').ce.apply(lambda s: all(len(x) > 1 for x in s)).sum()))
single = t[~merged]
print('single-CE rows', len(single), '| molecules with >=2 single-CE rows:',
      int((single.groupby('molecule_id').size() >= 2).sum()))
print('molecules with >=2 spectra:', int((g.size() >= 2).sum()))
print('molecules with both polarities:', int(g.ionization_mode.apply(lambda s: len(set(s)) > 1).sum()))
print('molecules with >1 adduct:', int(g.adduct.apply(lambda s: len(set(s)) > 1).sum()))
print('adducts:', t.adduct.value_counts().to_dict())
print('num_peaks median', int(t.ms2_mzs.apply(len).median()),
      '| rows >=50 peaks', int((t.ms2_mzs.apply(len) >= 50).sum()))
print('base_peak_intensity used? see grep; range', float(t.base_peak_intensity.min()), float(t.base_peak_intensity.max()))
