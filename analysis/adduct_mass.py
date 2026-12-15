"""Does the recorded adduct give the right neutral mass?

For every train spectrum we know the true structure (inchikey14) and therefore the true neutral
monoisotopic mass (pool_popularity.csv). neutral = precursor_mz - shift(adduct). If that is off by more
than the window, every candidate the pipeline considers is wrong and the molecule cannot be solved.

This is the one failure mode that is purely mechanical -- no model, no prior, no bet -- so a fix is a
guaranteed recall gain on the affected molecules.
"""
import io, sys, os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
pd.set_option('display.width', 220)

SHIFT = {
    '[M+H]+': 1.007276466, '[M+NH4]+': 18.03382555,
    '[M-H2O+H]+': 1.007276466 - 18.01056468, '[M-2H2O+H]+': 1.007276466 - 2 * 18.01056468,
    '[M+Na]+': 22.989218, '[M+K]+': 38.963158,
    '[M-H]-': -1.007276466, '[M-H2O-H]-': -1.007276466 - 18.01056468,
    '[M+CH2O2-H]-': -1.007276466 + 46.00547934, '[M+Cl]-': 34.969402,
}

POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
TRAIN = r'C:\Users\adity\Downloads\Enveda\data\train.parquet'

print('loading pool masses ...', flush=True)
pop = pd.read_csv(POP, usecols=['inchikey14', 'monoisotopic_mass', 'formula'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
mass = dict(zip(pop['inchikey14'], pd.to_numeric(pop['monoisotopic_mass'], errors='coerce')))
formula = dict(zip(pop['inchikey14'], pop['formula']))
print('pool rows', len(pop), 'with mass', int(np.isfinite(list(pd.to_numeric(pop['monoisotopic_mass'], errors='coerce'))).sum()))

print('loading train ...', flush=True)
t = pq.read_table(TRAIN, columns=['inchikey14', 'adduct', 'precursor_mz', 'ionization_mode']).to_pandas()
t = t.dropna(subset=['inchikey14', 'adduct', 'precursor_mz'])
t['inchikey14'] = t['inchikey14'].astype(str)
t['precursor_mz'] = pd.to_numeric(t['precursor_mz'], errors='coerce')
t = t.dropna(subset=['precursor_mz'])
n_rows = len(t)
t = t.drop_duplicates(subset=['inchikey14', 'adduct', 'precursor_mz'])
print('train spectra', n_rows, '-> unique (structure, adduct, precursor)', len(t))

t['shift'] = t['adduct'].map(SHIFT)
print('adducts not in the shift table:', int(t['shift'].isna().sum()),
      '| rows', int(t['shift'].isna().sum()), f'({t["shift"].isna().mean()*100:.2f} %)')
print('  their adducts:', t.loc[t['shift'].isna(), 'adduct'].value_counts().head(12).to_dict())

d = t.dropna(subset=['shift']).copy()
d['true_mass'] = d['inchikey14'].map(mass)
d = d[d['true_mass'].notna() & (d['true_mass'] > 30)]
d['neutral'] = d['precursor_mz'] - d['shift']
d['ppm'] = (d['neutral'] - d['true_mass']) / d['true_mass'] * 1e6
d['appm'] = d['ppm'].abs()
print('\nmolecules scored', len(d), '| distinct structures', d['inchikey14'].nunique())

print('\n|delta ppm| quantiles:',
      {q: round(float(d['appm'].quantile(q)), 2) for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)})
print('\nfraction of spectra whose neutral mass lands in the window:')
for tol in (2, 5, 10, 20, 50, 100, 1000):
    print(f'  {tol:>5} ppm : {float((d["appm"] <= tol).mean()):.4f}')

print('\nby adduct (top rows), share within 10 ppm:')
g = d.groupby('adduct').agg(n=('appm', 'size'), med=('appm', 'median'),
                            ge10=('appm', lambda s: float((s > 10).mean())))
g = g.sort_values('n', ascending=False)
print(g.head(16).round(3).to_string())

bad = d[d['appm'] > 100]
print(f'\ncatastrophic (>100 ppm): {len(bad)} spectra, {bad["inchikey14"].nunique()} structures '
      f'({len(bad)/len(d)*100:.2f} % of spectra)')
if len(bad):
    print(bad['adduct'].value_counts().head(10).to_dict())
    print('  examples (structure, adduct, precursor, true mass, ppm):')
    for r in bad.head(6).itertuples():
        print(f'    {r.inchikey14} {r.adduct:14} {r.precursor_mz:9.4f} {r.true_mass:9.4f} {r.ppm:9.1f}')
