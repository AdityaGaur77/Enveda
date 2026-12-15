"""Wide-pool gate, cheap version: is the truth findable among same-formula PubChem candidates without MS2?

For each of the 400 real (stand-in) molecules, take its same-formula set from the 55.9 M PubChem table and ask
where the true structure lands under priors we can compute for free:
    n_syn      how many times the record has been synthesised/reported (PubChem annotation volume)
    in_np      flagged natural product
    in_train   already has reference spectra in train.parquet
If the truth is routinely inside the top 25 by such a prior, a wide-pool tier can add it to the 20 free slots at
no risk. If it is uniformly buried at rank ~1000, only a real MS2 ranker can use the wide pool, and the idea is
much more expensive than it looked.
"""
import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P = r'C:\Users\adity\AppData\Local\Temp\opencode\np2\pool.parquet'
TRUTH = r'C:\Users\adity\Downloads\Enveda\work\validation_intel\visible_test_truth.parquet'
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'

pop = pd.read_csv(POP, usecols=['inchikey14', 'formula', 'monoisotopic_mass'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
f_of = dict(zip(pop['inchikey14'], pop['formula']))
m_of = dict(zip(pop['inchikey14'], pop['monoisotopic_mass']))

t = pd.read_parquet(TRUTH)
iks = list(dict.fromkeys(t['inchikey14'].astype(str)))
forms = [f_of[k] for k in iks]
ms = np.array([m_of[k] for k in iks])

lo, hi = ms.min() * (1 - 30e-6), ms.max() * (1 + 30e-6)
d = pq.read_table(P, columns=['ik14', 'formula', 'mass', 'n_syn', 'in_np', 'in_train'],
                  filters=[('mass', '>=', lo), ('mass', '<=', hi)]).to_pandas()
d = d[d['formula'].isin(set(forms))].copy()
d['ik14'] = d['ik14'].astype(str).str[:14]
d['n_syn'] = pd.to_numeric(d['n_syn'], errors='coerce').fillna(0)
d['in_np'] = (d['in_np'] == True).astype(np.int8)
d['in_train'] = (d['in_train'] == True).astype(np.int8)
print('same-formula rows for the 400 molecules:', len(d), '| distinct formulas', d['formula'].nunique())

truth_row = {k: i for i, k in enumerate(iks)}
d['is_truth'] = d['ik14'].map(lambda x: 1 if x in truth_row else 0)
print('truth rows found:', int(d['is_truth'].sum()), 'of', len(iks))

d['rank_syn'] = d.groupby('formula')['n_syn'].rank(ascending=False, method='min')
# ordinal rank by (-in_np, -n_syn, -in_train): documented natural products first, then reported, then train-covered
d = d.sort_values(['formula', 'in_np', 'n_syn', 'in_train'], ascending=[True, False, False, False])
d['rank_prior'] = d.groupby('formula').cumcount() + 1

tr = d[d['is_truth'] == 1]
print(f'\ntruth rank by n_syn only        : {dict((q, int(np.percentile(tr["rank_syn"], q))) for q in (10, 25, 50, 75, 90))}')
print(f'truth rank by (in_np,n_syn,train): {dict((q, int(np.percentile(tr["rank_prior"], q))) for q in (10, 25, 50, 75, 90))}')
for k in (1, 5, 10, 20, 25, 50, 100):
    print(f'  truth within top {k:>3}: {int((tr["rank_prior"] <= k).sum()):3} of {len(tr)}'
          f'  ({(tr["rank_prior"] <= k).mean():.3f})')
print('\nsame-formula set size in the wide pool:', dict((q, int(np.percentile(
    d.groupby("formula").size(), q))) for q in (25, 50, 75, 90)))
