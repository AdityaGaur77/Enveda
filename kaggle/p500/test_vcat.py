"""Offline test of vcat_cell.py on the enveda-np-examples panel (250 molecules, same instrument/pipeline as the test)."""
import json, os, sys, collections
sys.path.insert(0, r'C:\Users\adity\Downloads\Enveda\kaggle\p500')
import pandas as pd
import numpy as np

src = open(r'C:\Users\adity\Downloads\Enveda\kaggle\p500\vcat_cell.py', encoding='utf-8').read()
g = {'__name__': 'vcat_test'}
exec(compile(src, 'vcat_cell.py', 'exec'), g)

cat = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat\vendor_catalog.parquet')
cat = cat.sort_values('mass', kind='mergesort').reset_index(drop=True)
rows = json.load(open(r'C:\Users\adity\AppData\Local\Temp\opencode\np_rows.json'))
test = pd.DataFrame([{'molecule_id': r['inchikey14'], 'adduct': r['adduct'], 'precursor_mz': r['precursor_mz']} for r in rows])
plan = g['vc_plan'](cat, test)
print('plan molecules', len(plan))
truth = {r['inchikey14'] for r in rows}
n = len(truth)

# map smiles -> ik14 for the plan (catalog rows already carry ik14; recover it via the mass/smiles table)
lookup = {(round(float(r.mass), 5), str(r.smiles)): str(r.ik14) for r in cat.itertuples()}
# map smiles -> ik14 (catalog rows carry both)
smi2ik = {}
for r in cat.itertuples():
    smi2ik.setdefault(str(r.smiles), str(r.ik14))
hit = 0; ranks = []; sizes = []
for mid, ranked in plan.items():
    sizes.append(len(ranked))
    keys = [smi2ik.get(s) for s, *_ in ranked]
    if mid in keys:
        hit += 1; ranks.append(keys.index(mid) + 1)
print('hit', hit, '/', n, ' cand sizes med', int(np.median(sizes)), 'max', max(sizes))
print('rank1', sum(1 for r in ranks if r == 1), 'rank<=2', sum(1 for r in ranks if r <= 2),
      'rank<=4', sum(1 for r in ranks if r <= 4), 'rank<=8', sum(1 for r in ranks if r <= 8))
