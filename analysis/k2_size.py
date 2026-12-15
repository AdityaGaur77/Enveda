"""Sizing the wide-pool channel: for each real molecule, how many same-formula candidates does PubChem hold?

If the answer is 5 the wide pool is a free coverage upgrade. If it is 3,000 the idea needs a very good
scorer to be worth anything. Measure it on the 400 stand-in truths (all known, all in PubChem).
"""
import io, os, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P = r'C:\Users\adity\AppData\Local\Temp\opencode\np2\pool.parquet'
TRUTH = r'C:\Users\adity\Downloads\Enveda\work\validation_intel\visible_test_truth.parquet'
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'

pop = pd.read_csv(POP, usecols=['inchikey14', 'formula', 'monoisotopic_mass', 'smiles'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
f_of = dict(zip(pop['inchikey14'], pop['formula']))
m_of = dict(zip(pop['inchikey14'], pop['monoisotopic_mass']))

t = pd.read_parquet(TRUTH)
iks = list(dict.fromkeys(t['inchikey14'].astype(str)))
ms = np.array([m_of[k] for k in iks])
print('molecules', len(iks), '| mass range', round(ms.min(), 1), round(ms.max(), 1))

lo, hi = ms.min() * (1 - 30e-6), ms.max() * (1 + 30e-6)
t0 = time.time()
d = pq.read_table(P, columns=['ik14', 'formula', 'mass', 'in_np', 'n_syn', 'in_train'],
                  filters=[('mass', '>=', lo), ('mass', '<=', hi)]).to_pandas()
print(f'slice {lo:.2f}-{hi:.2f} Da: {len(d)} rows in {time.time() - t0:.1f}s')
print('rows flagged in_np in the slice:', int((d['in_np'] == True).sum()),
      '| in_train:', int((d['in_train'] == True).sum()))

pair = d.groupby('formula').size()
forms = [f_of[k] for k in iks]
cnt = np.array([int(pair.get(f, 0)) for f in forms])
print('\nsame-formula candidate count in the 55.9M table, per real molecule:')
print('  quantiles:', {q: int(np.percentile(cnt, q)) for q in (10, 25, 50, 75, 90, 99)})
print('  mean', round(float(cnt.mean()), 1), 'max', int(cnt.max()), 'zero', int((cnt == 0).sum()))

# and in our current 710k pool, for comparison
pool_formula = pop['formula'].value_counts()
cur = np.array([int(pool_formula.get(f, 0)) for f in forms])
print('\nsame-formula candidate count in the 710k COCONUT pool:')
print('  quantiles:', {q: int(np.percentile(cur, q)) for q in (10, 25, 50, 75, 90, 99)}, 'mean', round(float(cur.mean()), 1))

print(f'\nexpansion factor of the candidate list: median {np.median(cnt) / max(1, np.median(cur)):.0f}x')
print('NP-flagged share of the wide same-formula sets:',
      round(float(d.loc[d['in_np'] == True, 'formula'].isin(forms).sum()) / max(1, len(d[d["formula"].isin(forms)])), 4))

# is the truth itself present, and is it unique by ik14?
truth_ik = set(iks)
print('\ntruth present in the wide table:', int(d['ik14'].astype(str).str[:14].isin(truth_ik).sum()), 'of', len(iks))
